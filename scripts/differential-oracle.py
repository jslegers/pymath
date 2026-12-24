#!/usr/bin/env python3
"""Small real NumPy/pandas oracle used by differential tests (not an API emulator)."""
import json, sys
import numpy as np
import pandas as pd

payload=json.load(sys.stdin)
a=np.asarray(payload['matrix'], dtype=np.float64)
idx=payload.get('indices', [[0, 2], [1, 0]])
left=pd.DataFrame(payload.get('left', {'t':[1,3,5], 'x':[10,30,50]}))
right=pd.DataFrame(payload.get('right', {'t':[2,4], 'y':[200,400]}))
result={
 'advanced_index': a[tuple(np.asarray(v, dtype=np.intp) for v in idx)].tolist(),
 'mixed_advanced': np.arange(60).reshape(3,4,5)[np.array([[0],[2]]), np.array([1,3]), :].tolist(),
 'masked_sum': float(np.ma.array(payload.get('masked',[1,2,3]), mask=payload.get('mask',[False,True,False])).sum()),
 'rolling_mean': pd.Series(payload.get('series',[1,2,3,4])).rolling(2).mean().fillna(-1).tolist(),
 'merge_asof': pd.merge_asof(left.sort_values('t'),right.sort_values('t'),on='t').astype(object).where(pd.notna(pd.merge_asof(left.sort_values('t'),right.sort_values('t'),on='t')),None).to_dict(orient='records'),
 'broadcast_add': (np.array([[1,2,3],[4,5,6]]) + np.array([10,20,30])).tolist(),
 'axis_sum': np.asarray(payload['matrix']).sum(axis=0).tolist(),
 'matmul': (a @ a.T).tolist(),
 'unique': np.unique(np.array([4,1,4,2,1])).tolist(),
 'groupby_multi': pd.DataFrame({'g':['a','a','b','a'],'h':[1,2,1,1],'v':[2,3,5,7]}).groupby(['g','h'],as_index=False)['v'].sum().rename(columns={'v':'v_sum'}).to_dict(orient='records'),
}
print(json.dumps(result, allow_nan=False))
