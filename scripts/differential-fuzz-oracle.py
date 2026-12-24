#!/usr/bin/env python3
"""Deterministic NumPy oracle for thousands of broadcasting cases."""
import json, sys
import numpy as np
payload = json.load(sys.stdin)
out = []
for case in payload['cases']:
    out.append((np.asarray(case['a'], dtype=np.float64) + np.asarray(case['b'], dtype=np.float64)).tolist())
print(json.dumps(out, allow_nan=False, separators=(',', ':')))
