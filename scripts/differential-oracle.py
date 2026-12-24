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
 'masked_sum': float(np.ma.array(payload.get('masked',[1,2,3]), mask=payload.get('mask',[False,True,False])).sum()),
 'rolling_mean': pd.Series(payload.get('series',[1,2,3,4])).rolling(2).mean().fillna(-1).tolist(),
 'merge_asof': pd.merge_asof(left.sort_values('t'),right.sort_values('t'),on='t').astype(object).where(pd.notna(pd.merge_asof(left.sort_values('t'),right.sort_values('t'),on='t')),None).to_dict(orient='records'),
}
print(json.dumps(result, allow_nan=False))
