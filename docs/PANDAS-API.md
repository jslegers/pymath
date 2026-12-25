# pandas-compatible API (`src/science/dataframe.js`)

```js
import { DataFrame, Series, pandas, get_dummies, cut, qcut, crosstab } from 'pymath/pandas';
```

## Series
Construction, indexing (`at`, index labels), `map` / `apply` / `filter`

**Reductions:** `sum`, `mean`, `median`, `std`, `var`, `min`, `max`, `count`, `nunique`, `quantile`, `describe`

**Transforms:** `map`, `apply`, `clip`, `astype`, `fillna`, `dropna`, `interpolate`, `pct_change` / `pctChange`, `diff`, `cumsum`, `rank`, `sortValues`

**Rolling / expanding / ewm:** `rolling`, `expanding`, `ewm`

**Membership / logic:** `isin`, `between`, `duplicated`, `equals`, `copy`

**Top-k:** `nlargest`, `nsmallest`, `value_counts`, `unique`

**Datetime:** `.dt` accessor (`year`, `month`, `day`, `hour`, …)

## DataFrame
**IO:** `readCSV`, `toCSV`, `toJSON`, `toRecords` / `fromJSON`

**Indexing / structure:** `get`, `head`, `tail`, `sample`, `setIndex` / `set_index`, `resetIndex` / `reset_index`, `reindex`, `rename`, `assign`, `drop`, `copy`, `equals`, `pipe`

**Sorting / missing:** `sortValues` / `sort_values`, `dropna`, `fillna`, `dropDuplicates` / `drop_duplicates`

**Joins:** `join`, `merge`, `mergeAsOf`

**Reshape:** `melt`, `pivot`, `groupby` / `groupBy` + `agg`

**Stats:** `describe`, `corr`, `nlargest`, `nsmallest`, `pct_change`, `info`, `memory_usage`

**Apply:** `apply(fn, { axis })`

## Module helpers
`concat`, `merge`, `mergeAsOf`, `crosstab`, `get_dummies`, `cut`, `qcut`, `Categorical`, `MultiIndex`

## Limits
No full `loc`/`iloc` label engines, MultiIndex advanced indexing, sparse frames, or categorical arithmetic beyond helpers.


## Recent additions (v38)

Series: `mode`, `idxmin`/`idxmax`, `cumprod`/`cummin`/`cummax`, `round`, `where`/`mask`, `to_numpy`, `to_dict`

DataFrame: `to_dict`, `add_prefix`/`add_suffix`, `select_dtypes`, `cov`, `corrwith`, `where`, `idxmin`/`idxmax`

Helpers: `from_records`, `from_dict`
