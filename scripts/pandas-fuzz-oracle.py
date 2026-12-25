#!/usr/bin/env python3
import json, sys
import pandas as pd
cases = json.load(sys.stdin)
out = []
for rows in cases:
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(['region', 'product'], sort=False, dropna=False)['value'].sum().reset_index()
    out.append(grouped.rename(columns={'value': 'value_sum'}).to_dict(orient='records'))
json.dump(out, sys.stdout, separators=(',', ':'))
