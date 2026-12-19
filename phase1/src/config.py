"""Run-wide settings. Override with environment variables (run_all.py sets them)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("ASBD_DATA", os.path.join(ROOT, "data", "raw", "ipip_200k.csv.gz"))
RES = os.environ.get("ASBD_RESULTS", os.path.join(ROOT, "results"))
XPATH = os.path.join(RES, "X.npy")          # cleaned, shuffled transaction matrix (cache)
SEED = 42

QUICK = os.environ.get("ASBD_QUICK") == "1"  # smoke test: fewer supports / sizes
SWEEP_N = 20_000                            # support sweep size (pure-Python miners)
SUPPORTS = [0.40, 0.35, 0.30] if QUICK else [0.40, 0.35, 0.30, 0.25, 0.20]
SCALE_MAX = int(os.environ.get("ASBD_SCALE_MAX", 40_000 if QUICK else 200_000))
KNN_MAX_TRAIN = int(os.environ.get("ASBD_KNN_MAX_TRAIN", 100_000))   # kNN is O(train x test)
BENCH_TIMEOUT = int(os.environ.get("ASBD_TIMEOUT", 1500))           # seconds per run
os.makedirs(RES, exist_ok=True)
