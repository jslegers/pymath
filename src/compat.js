/** API parity helpers aligning pymath Python-style and JS-style entry points. */
import * as pyMath from "./core/python-math.js";
import * as np from "./science/ndarray.js";
import * as pd from "./science/dataframe.js";
import { SharedStorage, createSharedColumnView, normalizeDtype, promoteDtypes } from "./science/storage.js";
import { encodeArrayJSON, decodeArrayJSON, encodeDataFrameJSON, decodeDataFrameJSON, encodeNPY, decodeNPY } from "./science/serialization.js";

export const apiParity = Object.freeze({
  version: "0.2.0",
  namespaces: Object.freeze(["math", "np", "numpy", "pd", "pandas", "storage", "io"]),
});

export const io = Object.freeze({
  encodeArrayJSON,
  decodeArrayJSON,
  encodeDataFrameJSON,
  decodeDataFrameJSON,
  encodeNPY,
  decodeNPY,
  readCSV: pd.readCSV,
});

export function seriesToNDArray(series, { dtype = null } = {}) {
  if (!series || typeof series.toArray !== "function") {
    throw new TypeError("expected Series-like object with toArray()");
  }
  const values = series.toArray();
  const isNumeric = values.every((v) => v === null || v === undefined || (typeof v === "number" && Number.isFinite(v)));
  const resolvedDtype = dtype ?? (isNumeric ? "float64" : null);
  if (resolvedDtype) {
    const clean = values.map((v) => (v === null || v === undefined ? NaN : v));
    return np.asarray(clean, resolvedDtype);
  }
  return np.array(values);
}

export function dataframeToNDArray(df, columns = null, { dtype = "float64" } = {}) {
  if (!df || typeof df.columns === "undefined") {
    throw new TypeError("expected DataFrame-like object");
  }
  const cols = columns ?? df.columns;
  const rows = [];
  const n = df.shape ? df.shape[0] : df.get(cols[0]).length;
  for (let r = 0; r < n; r++) {
    const row = [];
    for (const c of cols) {
      const v = df.get(c).get(r);
      row.push(v === null || v === undefined ? NaN : Number(v));
    }
    rows.push(row);
  }
  return np.asarray(rows, dtype);
}

export function ndarrayToDataFrame(arr, columns = null) {
  const nd = np.asarray(arr);
  if (nd.ndim === 1) {
    const name = columns?.[0] ?? "col_0";
    return new pd.DataFrame({ [name]: nd.toArray() });
  }
  if (nd.ndim !== 2) {
    throw new RangeError("ndarrayToDataFrame requires a 1-D or 2-D array");
  }
  const [rows, cols] = nd.shape;
  const names = columns ?? Array.from({ length: cols }, (_, i) => `col_${i}`);
  if (names.length !== cols) {
    throw new RangeError("columns length must match array width");
  }
  const data = {};
  for (let c = 0; c < cols; c++) {
    const colVals = new Array(rows);
    for (let r = 0; r < rows; r++) colVals[r] = nd.get(r, c);
    data[names[c]] = colVals;
  }
  return new pd.DataFrame(data);
}

export {
  pyMath,
  np,
  pd,
  SharedStorage,
  createSharedColumnView,
  normalizeDtype,
  promoteDtypes,
};
