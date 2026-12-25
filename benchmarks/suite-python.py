#!/usr/bin/env python3
"""
Upstream library benchmark suite (NumPy / pandas / SciPy; Polars if installed).
Mirrors benchmarks/suite-pymath.mjs workloads where possible.
Output: JSON to stdout.
"""
from __future__ import annotations
import importlib
import json
import os
import statistics
import time
import tracemalloc

N = int(os.environ.get("BENCH_N", "256"))
ROWS = int(os.environ.get("BENCH_ROWS", "50000"))
R = int(os.environ.get("BENCH_REPEATS", "5"))

def bench(name, fn, rounds=R):
    fn()  # warmup
    samples = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    samples.sort()
    return {
        "name": name,
        "median_ms": round(statistics.median(samples), 3),
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
        "repeats": rounds,
    }

mods = {}
for name in ("numpy", "pandas", "scipy", "polars"):
    try:
        mods[name] = importlib.import_module(name)
    except ImportError:
        mods[name] = None

np = mods["numpy"]
pd = mods["pandas"]
sp = mods["scipy"]
pl = mods["polars"]

results = []
env = {"n": N, "rows": ROWS, "repeats": R, "libraries": {}}

tracemalloc.start()
snap0 = tracemalloc.take_snapshot()

if np is not None:
    env["libraries"]["numpy"] = np.__version__
    rng = np.random.default_rng(42)
    A = np.sin(np.arange(N * N, dtype=np.float64).reshape(N, N) * 0.01)
    B = np.cos(np.arange(N * N, dtype=np.float64).reshape(N, N) * 0.01)
    vec = np.sin(np.arange(N * 4) / 17.0)
    tone = np.sin(2 * np.pi * 8 * np.arange(1024) / 1024)
    results.append(bench("numpy.matmul", lambda: A @ B))
    results.append(bench("numpy.elementwise_add", lambda: A + B))
    results.append(bench("numpy.reduction_sum", lambda: A.sum()))
    results.append(bench("numpy.unique", lambda: np.unique(np.arange(ROWS) % 500)))
    results.append(bench("numpy.convolve", lambda: np.convolve(vec, [0.25, 0.5, 0.25])))
    x = np.arange(200, dtype=float)
    y = 0.5 * x * x + x
    results.append(bench("numpy.polyfit", lambda: np.polyfit(x, y, 2)))
    results.append(bench("numpy.fft_1024", lambda: np.fft.fft(tone)))

if pd is not None and np is not None:
    env["libraries"]["pandas"] = pd.__version__
    frame = pd.DataFrame({
        "key": np.arange(ROWS) % 100,
        "value": np.sin(np.arange(ROWS) / 13.0),
        "group": np.arange(ROWS) % 10,
    })
    results.append(bench("pandas.groupby_sum", lambda: frame.groupby("key", sort=False).sum()))
    results.append(bench("pandas.value_counts", lambda: frame["key"].value_counts()))
    results.append(bench("pandas.nlargest", lambda: frame.nlargest(100, "value")))
    results.append(bench("pandas.ewm", lambda: frame["value"].ewm(span=10).mean()))
    results.append(bench("pandas.pct_change", lambda: frame[["value"]].pct_change()))

if sp is not None and np is not None:
    env["libraries"]["scipy"] = sp.__version__
    x = np.arange(500, dtype=float)
    y = 2 * x + 0.1 * np.sin(x)
    tone = np.sin(2 * np.pi * 8 * np.arange(1024) / 1024)
    results.append(bench("scipy.linregress", lambda: sp.stats.linregress(x, y)))
    results.append(bench("scipy.welch", lambda: sp.signal.welch(tone, nperseg=256)))
    results.append(bench(
        "scipy.curve_fit",
        lambda: sp.optimize.curve_fit(lambda t, a, b: a * t + b, np.arange(50.0), 3 * np.arange(50.0) + 1, p0=[1, 0]),
    ))
    results.append(bench(
        "scipy.ks_2samp",
        lambda: sp.stats.ks_2samp(np.sin(np.arange(200.0)), np.cos(np.arange(200.0))),
    ))
    results.append(bench(
        "scipy.wasserstein",
        lambda: sp.stats.wasserstein_distance(np.arange(100.0), np.arange(100.0) + 5),
    ))

if pl is not None:
    env["libraries"]["polars"] = pl.__version__
    pdf = pl.DataFrame({
        "key": [i % 100 for i in range(min(ROWS, 20_000))],
        "value": [__import__("math").sin(i / 13.0) for i in range(min(ROWS, 20_000))],
        "group": [i % 10 for i in range(min(ROWS, 20_000))],
    })
    results.append(bench(
        "polars.lazy_filter_select",
        lambda: pdf.lazy().filter(pl.col("value") > 0).select("key", "value").sort("value", descending=True).limit(100).collect(),
    ))
    results.append(bench(
        "polars.lazy_groupby",
        lambda: pdf.lazy().group_by("group").agg(pl.col("value").sum()).collect(),
    ))
else:
    env["libraries"]["polars"] = None

snap1 = tracemalloc.take_snapshot()
stats = snap1.compare_to(snap0, "lineno")
top = sum(s.size_diff for s in stats if s.size_diff > 0)

report = {
    "suite": "upstream",
    "environment": env,
    "memory": {"tracemalloc_peak_diff_mb": round(top / 1e6, 3)},
    "results": results,
}
print(json.dumps(report, indent=2))
