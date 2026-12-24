#!/usr/bin/env python3
"""Comparable local baselines for NumPy, pandas, SciPy and Polars (when installed)."""
import importlib, json, statistics, time
N = 1000
results = {}
def measure(fn, rounds=5):
    fn(); samples=[]
    for _ in range(rounds):
        start=time.perf_counter(); fn(); samples.append((time.perf_counter()-start)*1000)
    return round(statistics.median(samples), 3)
mods={}
for name in ('numpy','pandas','scipy','polars'):
    try: mods[name]=importlib.import_module(name)
    except ImportError: results[name]={'available':False}
np=mods.get('numpy')
if np is not None:
    a=np.random.default_rng(42).random((N,N)); b=np.random.default_rng(43).random((N,N))
    results['numpy']={'available':True,'version':np.__version__,'gemm_1000x1000_ms':measure(lambda: a@b)}
pd=mods.get('pandas')
if pd is not None:
    frame=pd.DataFrame({'key':np.arange(500_000)%1000,'value':np.arange(500_000,dtype='float64')})
    results['pandas']={'available':True,'version':pd.__version__,'groupby_500k_ms':measure(lambda:frame.groupby('key',sort=False)['value'].sum())}
sp=mods.get('scipy')
if sp is not None and np is not None:
    a=np.random.default_rng(42).random((N,N))
    results['scipy']={'available':True,'version':sp.__version__,'lu_factor_1000_ms':measure(lambda:sp.linalg.lu_factor(a))}
pl=mods.get('polars')
if pl is not None:
    frame=pl.DataFrame({'key':[i%1000 for i in range(500_000)],'value':list(range(500_000))})
    results['polars']={'available':True,'version':pl.__version__,'groupby_500k_ms':measure(lambda:frame.group_by('key').agg(pl.col('value').sum()))}
print(json.dumps(results,indent=2))
