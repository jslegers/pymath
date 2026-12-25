# pymath v38 — pandas & Polars completeness (pass 2)

Second audit pass after v37.

## pandas
- Series cumulative ops, mode, idxmin/max, where/mask, to_numpy/to_dict
- DataFrame cov, corrwith, select_dtypes, prefix/suffix, to_dict
- from_records / from_dict helpers

## Polars
- forward/backward fill, isBetween, richer string exprs
- LazyFrame.joinAsof
