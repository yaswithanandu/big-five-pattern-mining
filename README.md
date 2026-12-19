# Mining Behavioral Patterns to Predict Personality Traits

Course project for **ASBD**, IIITDM Kancheepuram.
It applies frequent-pattern mining, classification and clustering to the IPIP-FFM Big Five
survey (≈1M responses, 50 Likert items). The project ran in two phases:

| Phase | Stack | Focus |
|---|---|---|
| [Phase 1 — Mid-sem](phase1-midsem/) | Pure Python (from scratch) | 10 frequent-itemset miners, association rules, CBA vs DT/NB/kNN |
| [Phase 2 — End-sem](phase2-endsem/) | PySpark (RDD + MLlib) | Distributed miners, GA/LCS classifiers, MLP, clustering, prediction explanation |

**Team:** Yaswitha Nandu Yalamanchali · Deetya Ashish Mehta

**Report:** [`reports/ASBD_Report.pdf`](reports/) (Part I mid-sem, Part II end-sem)

**Try it:** the interactive profilers answer the 50 questions and show every model's prediction in the browser, with no install needed.
- [`phase1-midsem/profiler.html`](phase1-midsem/profiler.html): CBA rule-based profiler
- [`phase2-endsem/Big_Five_Spark_Profiler.html`](phase2-endsem/Big_Five_Spark_Profiler.html): DT, NB, MLP, RF, GA, LCS, k-means and GMM, all run in JavaScript

---

## Task setup
- **Data cleaning:** 1,015,341 rows → 603,322 (IPC = 1, no missing or zero answers).
- **Target:** each trait's tertile (Low / Moderate / High), predicted **from the other four traits' 40 answers** so a trait's own items never leak into its prediction.
- **Metric:** macro-F1 on an 80/20 split, averaged over the five traits.

## Phase 1: Mid-sem (pure Python)
- **Miners:** Apriori, DHP, DIC, Partitioning, FP-Growth, ECLAT (bitset/set), CHARM, A-Close, Max-Miner, MFI-from-CFI. All were validated against mlxtend and brute force on 60 random datasets with support ties.
- **Rules:** lift → productive → cross-trait filtering, ranked by null-invariant measures (Kulczynski, IR).
- **Classification (mean macro-F1):** DT 0.496 · kNN 0.482 · NB 0.476 · CBA 0.432.

## Phase 2: End-sem (PySpark)
- **Miners on Spark:** Apriori, DHP, transaction reduction, SON partitioning, vertical ECLAT, A-Close, Pincer-Search, and **MAFIA** (beyond class). All 8 match MLlib FPGrowth at minsup 0.40 and 0.30.
- **Scaling to 603k rows at minsup 0.30:** SON 52 s · ECLAT 104 s · MAFIA 109 s.
- **Classification (mean macro-F1):**

  | MLP | Random Forest* | Decision Tree | Naive Bayes | Genetic Algorithm | Bucket-brigade LCS |
  |---|---|---|---|---|---|
  | **0.528** | 0.501 | 0.498 | 0.475 | 0.434 | 0.312 |

  \*Algorithms not covered in class: MAFIA, Random Forest, GMM.
- **Clustering:** k-means, k-medians, k-modes, divisive, agglomerative, DBSCAN, **GMM**. Silhouette ≤ 0.18 for all of them: Big Five responses form a continuum, not discrete "types".
- **Explanation:** one respondent's prediction is traced through the DT path, NB per-item contributions, the GA rule that fired and the LCS chain.

## Repository layout
```
phase1-midsem/
  src/                  miners, rules, CBA, classifiers, benchmarks
  demo/                 profiler builder
  results/              CSVs + figures from the full run
  profiler.html
phase2-endsem/
  ASBD_endsem.ipynb             clean notebook
  ASBD_endsem_executed.ipynb    full-data run with outputs
  results_endsem/               CSVs + figures e01–e15
  Big_Five_Spark_Profiler.html
reports/
  ASBD_Report.pdf
```

## Getting the data
The dataset is not included because of its size (397 MB). Download it from Open Psychometrics:
```bash
wget https://openpsychometrics.org/_rawdata/IPIP-FFM-data-8Nov2018.zip
unzip IPIP-FFM-data-8Nov2018.zip      # → IPIP-FFM-data-8Nov2018/data-final.csv
```

## Running
**Phase 1** (Python ≥ 3.10):
```bash
cd phase1-midsem
pip install -r requirements.txt
python3 src/run_all.py --data /path/to/data-final.csv --quick   # smoke test
python3 src/run_all.py --data /path/to/data-final.csv           # full run (~2–3 h)
```

**Phase 2** (PySpark ≥ 3.5; tested on 3.5.3 and 4.0 / Colab):
```bash
pip install pyspark pandas numpy matplotlib scipy
export ASBD_DATA=/path/to/data-final.csv
jupyter notebook phase2-endsem/ASBD_endsem.ipynb
```
On Colab, upload the notebook, run the `wget` cell above, and set `DATA_PATH`.

## Data credit
IPIP-FFM data collected by [Open Psychometrics](https://openpsychometrics.org/) using the
International Personality Item Pool (Goldberg, 1992). Used here for educational purposes.
