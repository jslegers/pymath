/** High-level storage, DataFrame, and NDArray interoperability helpers. */
import { SharedStorage, createSharedColumnView, normalizeDtype } from "./storage.js";
import { DataFrame, Series } from "./dataframe.js";
import { NDArray } from "./ndarray.js";

function hasActiveMask(mask) {
  if (!mask) return false;
  if (Array.isArray(mask)) return mask.some(Boolean);
  if (ArrayBuffer.isView(mask)) {
    for (let i = 0; i < mask.length; i++) if (mask[i]) return true;
    return false;
  }
  return Boolean(mask);
}

/**
 * Adopt a SharedStorage or shared column view into an NDArray when no active nullMask is set.
 * Returns { array, zeroCopy } so callers can verify whether a copy was avoided.
 */
export function sharedStorageToNDArray(storage, shape = null, options = {}) {
  if (!storage || !storage.data || !ArrayBuffer.isView(storage.data)) {
    throw new TypeError("expected SharedStorage or column view with typed data");
  }
  const nullMask = options.nullMask ?? storage.nullMask ?? null;
  const resolvedShape = shape ?? [storage.length ?? storage.data.length];
  const dtype = options.dtype ?? storage.dtype ?? "float64";
  const offset = options.offset ?? storage.offset ?? 0;

  if (!hasActiveMask(nullMask) && offset === 0 && normalizeDtype(dtype) === storage.dtype) {
    return {
      array: new NDArray(storage, resolvedShape, { ...options, dtype: storage.dtype, offset: 0 }),
      zeroCopy: true,
    };
  }

  const len = resolvedShape.reduce((a, b) => a * b, 1);
  const out = new Array(len);
  for (let i = 0; i < len; i++) {
    const isNull = nullMask ? Boolean(nullMask[i]) : false;
    out[i] = isNull ? NaN : storage.data[offset + i];
  }
  return {
    array: new NDArray(out, resolvedShape, { ...options, dtype }),
    zeroCopy: false,
  };
}

/**
 * Build a DataFrame from a map of SharedStorage / column-view columns.
 * Adopts columns zero-copy when every column has no active nullMask and offset === 0.
 */
export function dataFrameFromSharedColumns(columnsMap, options = {}) {
  if (!columnsMap || typeof columnsMap !== "object" || Array.isArray(columnsMap)) {
    throw new TypeError("expected plain object mapping column names to SharedStorage or views");
  }
  const entries = Object.entries(columnsMap);
  if (!entries.length) return new DataFrame([], options);

  const nullMasksMap = options.nullMasks && typeof options.nullMasks === "object" ? options.nullMasks : null;
  const canZeroCopy = entries.every(([name, col], idx) => {
    if (!col || !ArrayBuffer.isView(col.data)) return false;
    const mask = nullMasksMap?.[name] ?? nullMasksMap?.[idx] ?? col.nullMask ?? null;
    const off = col.offset ?? 0;
    return !hasActiveMask(mask) && off === 0;
  });

  if (canZeroCopy) {
    return new DataFrame(columnsMap, options);
  }

  const materialised = {};
  for (const [name, col] of entries) {
    if (typeof col.toArray === "function") {
      materialised[name] = col.toArray();
    } else {
      const len = col.length ?? col.data.length;
      const off = col.offset ?? 0;
      const mask = col.nullMask ?? null;
      materialised[name] = Array.from({ length: len }, (_, i) => (mask && mask[i] ? null : col.data[off + i]));
    }
  }
  return new DataFrame(materialised, options);
}

/**
 * Compute column-wise summary stats (count, nulls, min, max, mean, variance)
 * directly from SharedStorage or shared column views.
 */
export function summarizeSharedColumn(viewOrStorage) {
  const view = typeof viewOrStorage.get === "function"
    ? viewOrStorage
    : createSharedColumnView(viewOrStorage);
  let count = 0;
  let nulls = 0;
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  const values = [];

  for (let i = 0; i < view.length; i++) {
    const v = view.get(i);
    if (v === null || v === undefined || Number.isNaN(v)) {
      nulls++;
      continue;
    }
    const num = typeof v === "boolean" ? (v ? 1 : 0) : Number(v);
    if (!Number.isFinite(num)) continue;
    count++;
    sum += num;
    if (num < min) min = num;
    if (num > max) max = num;
    values.push(num);
  }

  const mean = count ? sum / count : NaN;
  const variance = count
    ? values.reduce((acc, x) => acc + (x - mean) ** 2, 0) / count
    : NaN;

  return {
    dtype: view.dtype,
    length: view.length,
    count,
    nulls,
    min: count ? min : NaN,
    max: count ? max : NaN,
    mean,
    variance,
  };
}

/**
 * Export a DataFrame into a columnar SharedStorage bundle (one SharedStorage per numeric/bool column).
 */
export function dataFrameToSharedColumns(df, { shared = false } = {}) {
  if (!(df instanceof DataFrame)) {
    throw new TypeError("expected DataFrame instance");
  }
  const columns = {};
  const nullMasks = {};
  for (const col of df.columns) {
    const series = df.get(col);
    const arr = series.toArray();
    const allBool = arr.every((v) => v === null || v === undefined || typeof v === "boolean");
    const dtype = allBool ? "bool" : "float64";
    const mask = new Uint8Array(arr.length);
    const dense = new (dtype === "bool" ? Uint8Array : Float64Array)(arr.length);
    let hasNull = false;
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (v === null || v === undefined || (typeof v === "number" && Number.isNaN(v))) {
        mask[i] = 1;
        hasNull = true;
      } else {
        dense[i] = dtype === "bool" ? (v ? 1 : 0) : Number(v);
      }
    }
    columns[col] = SharedStorage.fromValues(dense, dtype, { shared });
    nullMasks[col] = hasNull ? mask : null;
  }
  return { length: df.length, columns, nullMasks };
}

export { Series };
