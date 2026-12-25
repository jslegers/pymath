# Polars-inspired API (`src/science/polars.js`)

```js
import { polars, lazy, col, lit, when, fromRecords } from 'pymath/polars';
```

## LazyFrame
Plan ops (executed at `collect()`):

| Op | Notes |
|----|-------|
| `select` / `withColumns` / `withColumn` | Expressions need `.alias` |
| `filter` | Expr or predicate fn |
| `drop` / `dropNulls` | |
| `sort` / `limit` / `head` / `tail` / `slice` | |
| `unique` | via `dropDuplicates` |
| `join` | |
| `groupBy(...).agg(spec)` | |
| `rename(mapping)` | |
| `withRowCount(name?)` | |
| `melt` / `unpivot` | long form |
| `sample` / `reverse` | |
| `collect` / `collectAsync` / `explain` | |

## Expr
Arithmetic: `add` `sub` `mul` `div`  
Compare: `eq` `neq` `gt` `ge` `lt` `le`  
Logic: `and` `or`  
Null: `isNull` `isNotNull` `fillNull` `isNan` `isFinite`  
Math: `abs` `round` `floor` `ceil` `log` `exp` `clip`  
Agg (in group context): `sum` `mean` `min` `max` `count` `median` `std` `var` `quantile` `mode` `nUnique`  
String: `strSlice` `strReplaceAll` `contains` `startsWith` `endsWith` `lower` `upper`  
Window-ish: `shift` `diff` `cumsum` `isUnique` `isDuplicated`  
Other: `alias` `cast` `isIn` `between`

## Helpers
`col`, `lit`, `when(...).then(...).otherwise(...)`, `lazy`, `fromRecords`, `readCsv`, `concat`

## Limits
No streaming engine, no query optimizer beyond linear plan replay, no Arrow zero-copy execution. Expressions re-evaluate per row in JS.


## Recent additions (v38)

Expr: `forwardFill`/`backwardFill`, `fillNan`, `isBetween`, `strLen`, `strContains`, `strStartsWith`/`strEndsWith`, `strToLower`/`strToUpper`, `strSplit`

LazyFrame: `joinAsof`
