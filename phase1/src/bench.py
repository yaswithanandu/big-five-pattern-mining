"""Benchmark driver. Each run is a fresh subprocess so that
  * time   = wall clock of the miner call only (includes its own layout conversion),
  * memory = peak RSS of the process minus RSS just before the call (same method for all),
  * a hard timeout marks the run as DNF instead of hanging the sweep.
Results append to results/bench.csv (resumable: finished runs are skipped).

  python3 bench.py prep  [data.csv(.gz)]      # cache X as results/X.npy (shuffled, seed 42)
  python3 bench.py sweep                       # support sweep at N=20k
  python3 bench.py scale                       # runtime vs N at minsup 0.30
"""
import csv
import os
import resource
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

XPATH = config.XPATH
OUT = os.path.join(config.RES, "bench.csv")
FIELDS = ["experiment", "algo", "n", "minsup", "status", "seconds", "peak_mb", "itemsets"]
TIMEOUT = config.BENCH_TIMEOUT

SUPPORTS = config.SUPPORTS
SWEEP_ALGOS = ["apriori", "dic", "dhp", "partition", "fpgrowth", "eclat", "eclat_set",
               "charm", "aclose", "maxminer"]


def scale_ns():
    n = min(len(np.load(XPATH, mmap_mode="r")), config.SCALE_MAX)
    return [s for s in (10_000, 20_000, 40_000, 80_000, 160_000, 320_000, 640_000) if s < n] + [n]

SCALE_ALGOS = ["apriori", "fpgrowth", "eclat", "charm"]


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # Linux: KB


def worker(algo, n, minsup):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fim
    X = np.load(XPATH)[:n]
    mc = fim.min_count(len(X), minsup)
    f = {"apriori": fim.apriori, "dic": fim.dic, "fpgrowth": fim.fpgrowth,
         "dhp": lambda X, mc: fim.dhp(X, mc, buckets=16384),
         "eclat": fim.eclat, "eclat_set": lambda X, mc: fim.eclat(X, mc, tidset="set"),
         "charm": fim.charm, "aclose": fim.aclose, "maxminer": fim.maxminer,
         "partition": fim.partition}[algo]
    base = rss_mb()
    t = time.perf_counter()
    r = f(X, mc)
    sec = time.perf_counter() - t
    print(f"{sec:.4f},{rss_mb() - base:.1f},{len(r)}")


def done_keys():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as fh:
        return {(r["experiment"], r["algo"], r["n"], r["minsup"]) for r in csv.DictReader(fh)}


def run(experiment, algo, n, minsup):
    key = (experiment, algo, str(n), str(minsup))
    if key in done_keys():
        return
    try:
        p = subprocess.run([sys.executable, __file__, "worker", algo, str(n), str(minsup)],
                           capture_output=True, text=True, timeout=TIMEOUT)
        sec, mb, cnt = p.stdout.strip().split(",") if p.returncode == 0 else ("", "", "")
        status = "ok" if p.returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        sec, mb, cnt, status = "", "", "", "DNF"
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        w.writerow(dict(zip(FIELDS, [experiment, algo, n, minsup, status, sec, mb, cnt])))
    print(f"{experiment:5} {algo:10} n={n:<7} s={minsup:<5} {status:5} {sec}s {mb}MB {cnt}", flush=True)
    return status


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "worker":
        worker(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    elif cmd == "prep":
        from data import load_raw, prepare
        X = prepare(load_raw(sys.argv[2] if len(sys.argv) > 2 else config.DATA))["X"]
        X = X[np.random.default_rng(42).permutation(len(X))]
        os.makedirs(os.path.dirname(XPATH), exist_ok=True)
        np.save(XPATH, X)
        print("saved", X.shape)
    elif cmd == "sweep":
        for algo in SWEEP_ALGOS:
            for s in SUPPORTS:                       # high -> low; stop after first DNF
                if run("sweep", algo, config.SWEEP_N, s) == "DNF":
                    break
    elif cmd == "scale":
        for algo in SCALE_ALGOS:
            for n in scale_ns():
                if run("scale", algo, n, 0.30) == "DNF":
                    break
