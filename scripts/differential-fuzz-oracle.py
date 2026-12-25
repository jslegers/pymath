#!/usr/bin/env python3
"""Deterministic NumPy oracle for broadcasting, advanced gather and indexed assignment."""
import json, sys
import numpy as np
payload = json.load(sys.stdin)
out = []
for case in payload['cases']:
    a = np.asarray(case['a'], dtype=np.float64)
    b = np.asarray(case['b'], dtype=np.float64)
    result = {'add': (a + b).tolist()}
    if 'rows' in case:
        rows = np.asarray(case['rows'], dtype=np.int64)
        cols = np.asarray(case['cols'], dtype=np.int64)
        result['gather'] = a[rows, cols].tolist()
        assigned = a.copy()
        assigned[rows, cols] = np.asarray(case['values'], dtype=np.float64)
        result['assigned'] = assigned.tolist()
    out.append(result)
print(json.dumps(out, allow_nan=False, separators=(',', ':')))
