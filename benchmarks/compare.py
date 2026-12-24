"""Equivalent NumPy/pandas benchmark suite; requires optional numpy and pandas."""
import json, statistics, time
try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise SystemExit('Install optional benchmark dependencies: python -m pip install numpy pandas') from exc
N=256; R=5
A=np.sin(np.arange(N*N,dtype=np.float64).reshape(N,N)); B=np.cos(np.arange(N*N,dtype=np.float64).reshape(N,N))
df=pd.DataFrame({'key':np.arange(N*16)%100,'value':np.sin(np.arange(N*16))})
def bench(name,fn):
    fn(); xs=[]
    for _ in range(R):
        t=time.perf_counter(); fn(); xs.append((time.perf_counter()-t)*1000)
    return {'name':name,'median_ms':round(statistics.median(xs),3),'min_ms':round(min(xs),3),'repeats':R}
print(json.dumps({'environment':{'numpy':np.__version__,'pandas':pd.__version__,'n':N},'results':[bench('numpy.matmul',lambda: A@B),bench('pandas.groupby-multi',lambda:df.groupby(['key']).sum()),bench('pandas.merge_asof',lambda:pd.merge_asof(df.sort_values('value'),df.sort_values('value'),on='value',direction='nearest'))]},indent=2))
