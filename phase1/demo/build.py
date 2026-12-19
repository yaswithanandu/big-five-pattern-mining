"""Inline <results>/profiler_model.json into the page template -> <results>/profiler.html"""
import json
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(D, "..", "src"))
import config

raw = open(os.path.join(config.RES, "profiler_model.json")).read()
m = json.loads(raw)
html = (open(os.path.join(D, "profiler_template.html")).read()
        .replace("__MODEL__", raw)
        .replace("__NTRAIN__", f"{m['n_train_rows']:,}")
        .replace("__NROWS__", f"{m['n_rows']:,}"))
out = os.path.join(config.RES, "profiler.html")
open(out, "w").write(html)
print("built", out, len(html), "bytes")
