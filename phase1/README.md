# ASBD — Mining Behavioral Patterns to Predict Personality Traits

Frequent-itemset mining, association rules and classification on the IPIP-FFM Big-Five
survey (openpsychometrics.org, `IPIP-FFM-data-8Nov2018.zip` → `data-final.csv`).

## 1. Setup (Ubuntu / Linux, Python ≥ 3.10)

```bash
sudo apt install python3-venv          # once, if venv is missing
cd asbd
python3 -m venv .venv
source .venv/bin/activate              # run this in every new terminal
pip install -r requirements.txt
```

## 2. Run

```bash
# smoke test first (~10–15 min): checks everything works on your machine
python3 src/run_all.py --data /path/to/data-final.csv --results results_quick --quick

# full run (~2–3 h): writes everything to results/
python3 src/run_all.py --data /path/to/data-final.csv
```

Long runs are safe to interrupt: re-run the same command and benchmark rows that already
finished are skipped. To run only some stages: `--only classify rules profiler figs demo`.

| Stage | What it does | Output (in results/) |
|---|---|---|
| prep | clean (IPC==1, drop 0/missing), reverse-score, High/Low items, shuffle | `X.npy` |
| validate | Apriori, DIC, DHP, ECLAT, Partitioning vs mlxtend on real data | console |
| test | all 10 miners vs brute force on 60 random datasets with support ties | console |
| sweep | runtime + memory vs minsup, N = 20,000 (pure-Python miners) | `bench.csv` |
| scale | runtime vs N at minsup 0.30, up to 200k rows | `bench.csv` |
| classify | DT, NB, kNN, CBA per trait (cross-trait features) + leaky bound | `classification.csv`, `confusion.json`, `cba_rules.txt` |
| rules | rule generation → lift > 1.1 → productive → cross-trait, ranked by Kulczynski | `rules_*.csv` |
| profiler | trains the demo's CBA models, exports JSON + JS/Python parity cases | `profiler_model.json` |
| figs | report figures 1–7 | `figs/*.png`, `compression.csv`, `null_invariance.csv` |
| demo | builds the standalone profiler page (open in any browser) | `profiler.html` |

### What changes with the full dataset
- **classify, rules, profiler** use every cleaned row (80/20 split).
- **sweep** stays at N = 20,000 on purpose: pure-Python Apriori/DIC/A-Close at minsup 0.20
  take ~10 min each at that size and scale linearly with N.
- **scale** goes up to 200,000 rows (`ASBD_SCALE_MAX` to change). FP-Growth needs ~1.3 GB
  RAM at 200k; lower the cap on an 8 GB laptop if memory is tight.
- **kNN** trains on at most 100,000 rows (`ASBD_KNN_MAX_TRAIN`), because prediction cost
  grows with train × test size. Other models use the full training split.

## 3. Code map (src/)
- `config.py` paths, seed, sizes (all overridable by environment variables)
- `data.py` KDD: cleaning, reverse key, items, tertile targets, cross-trait masks, item wording
- `fim.py` Apriori, DHP, DIC, Partitioning, FP-Growth, ECLAT (bitset/set), CHARM, A-Close, Max-Miner
- `rules.py` interest measures (conf, lift, leverage, conviction, χ², Kulczynski, IR), improvement, filters
- `cba.py` CBA-RG + CBA-CB (M1 coverage pruning, default class, min-error cut)
- `classify.py`, `rules_export.py`, `profiler_export.py`, `bench.py`, `figs.py`, `validate.py`, `test_random.py`
- `demo/` profiler page template + builder

`results_200k_sample/` holds the complete results from a 200,000-row random sample
(118,883 rows after cleaning) for comparison.
