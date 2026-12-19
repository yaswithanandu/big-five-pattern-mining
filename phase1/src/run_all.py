"""One command for the whole pipeline.

  python3 src/run_all.py --data data-final.csv                 # full run (~2-3 h on a laptop)
  python3 src/run_all.py --data data-final.csv --quick         # smoke test (~10 min)
  python3 src/run_all.py --data data-final.csv --only classify rules profiler figs

Stages (in order): prep validate test sweep scale classify rules profiler figs demo
Results go to --results (default: results/). Benchmark runs are resumable: finished
(algo, n, minsup) rows in bench.csv are skipped, so re-running continues where it stopped.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STAGES = {
    "prep":     [f"{HERE}/bench.py", "prep"],
    "validate": [f"{HERE}/validate.py", "20000", "0.40,0.30"],
    "test":     [f"{HERE}/test_random.py"],
    "sweep":    [f"{HERE}/bench.py", "sweep"],
    "scale":    [f"{HERE}/bench.py", "scale"],
    "classify": [f"{HERE}/classify.py"],
    "rules":    [f"{HERE}/rules_export.py"],
    "profiler": [f"{HERE}/profiler_export.py"],
    "figs":     [f"{HERE}/figs.py"],
    "demo":     [f"{ROOT}/demo/build.py"],
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True, help="IPIP-FFM data-final.csv (tab-separated; .gz ok)")
ap.add_argument("--results", default=os.path.join(ROOT, "results"))
ap.add_argument("--quick", action="store_true", help="fewer supports / sizes, for a smoke test")
ap.add_argument("--only", nargs="+", choices=list(STAGES), help="run just these stages")
ap.add_argument("--skip", nargs="+", choices=list(STAGES), default=[], help="skip these stages")
a = ap.parse_args()

if not os.path.exists(a.data):
    sys.exit(f"Data file not found: {a.data}")
env = dict(os.environ, ASBD_DATA=os.path.abspath(a.data), ASBD_RESULTS=os.path.abspath(a.results),
           ASBD_QUICK="1" if a.quick else "0", PYTHONUNBUFFERED="1")
todo = [s for s in (a.only or STAGES) if s not in a.skip]
t0 = time.time()
for stage in todo:
    print(f"\n=== {stage} " + "=" * (60 - len(stage)), flush=True)
    t = time.time()
    r = subprocess.run([sys.executable] + STAGES[stage], cwd=HERE, env=env)
    print(f"--- {stage}: {'ok' if r.returncode == 0 else 'FAILED'} in {time.time() - t:.0f}s", flush=True)
    if r.returncode != 0:
        sys.exit(f"Stage '{stage}' failed (exit {r.returncode}). Fix it, then resume with --only "
                 + " ".join(todo[todo.index(stage):]))
print(f"\nAll stages done in {(time.time() - t0) / 60:.1f} min. Results in {a.results}")
