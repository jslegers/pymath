/** Shared typed numerical storage engine for NDArray views and DataFrame columns. */

export const DTYPES = Object.freeze({
  float64: Float64Array,
  float32: Float32Array,
  int32: Int32Array,
  uint32: Uint32Array,
  int16: Int16Array,
  uint16: Uint16Array,
  int8: Int8Array,
  uint8: Uint8Array,
  bool: Uint8Array,
});

export const DTYPE_NAMES = new Map(Object.entries(DTYPES).map(([k, v]) => [v, k]));

export const DTYPE_BYTES = Object.freeze({
  float64: 8,
  float32: 4,
  int32: 4,
  uint32: 4,
  int16: 2,
  uint16: 2,
  int8: 1,
  uint8: 1,
  bool: 1,
});

export function normalizeDtype(dtype = "float64") {
  if (typeof dtype === "function") {
    const name = DTYPE_NAMES.get(dtype);
    if (!name) throw new TypeError(`unsupported dtype: ${dtype}`);
    return name;
  }
  const key = String(dtype ?? "float64").toLowerCase();
  if (!Object.prototype.hasOwnProperty.call(DTYPES, key)) {
    throw new TypeError(`unsupported dtype: ${dtype}`);
  }
  return key;
}

export function dtypeConstructor(dtype = "float64") {
  return DTYPES[normalizeDtype(dtype)];
}

export function isTypedArrayDtype(dtype) {
  return Object.prototype.hasOwnProperty.call(DTYPES, String(dtype ?? "").toLowerCase());
}

export function promoteDtypes(a, b) {
  const da = normalizeDtype(a);
  const db = normalizeDtype(b);
  if (da === db) return da;
  if (da === "float64" || db === "float64") return "float64";
  if (da === "float32" || db === "float32") {
    if (da === "int32" || db === "int32" || da === "uint32" || db === "uint32") return "float64";
    return "float32";
  }
  const order = ["bool", "uint8", "int8", "uint16", "int16", "uint32", "int32"];
  const ia = order.indexOf(da);
  const ib = order.indexOf(db);
  if (ia === -1 || ib === -1) return "float64";
  const pair = new Set([da, db]);
  if (pair.has("uint32") && (pair.has("int8") || pair.has("int16") || pair.has("int32"))) return "float64";
  if (pair.has("int32")) return "int32";
  if (pair.has("uint16") && pair.has("int8")) return "int32";
  if (pair.has("uint16")) return "uint16";
  if (pair.has("int16")) return "int16";
  if (pair.has("uint8") && pair.has("int8")) return "int16";
  return order[Math.max(ia, ib)];
}

export class SharedStorage {
  constructor({ dtype = "float64", length = 0, buffer = null, byteOffset = 0, shared = false } = {}) {
    this.dtype = normalizeDtype(dtype);
    const Ctor = DTYPES[this.dtype];
    const bpe = Ctor.BYTES_PER_ELEMENT;
    if (buffer !== null) {
      const byteLength = length * bpe;
      this.buffer = buffer;
      this.byteOffset = byteOffset;
      this.length = length;
      this.data = new Ctor(buffer, byteOffset, length);
      this.shared = typeof SharedArrayBuffer !== "undefined" && buffer instanceof SharedArrayBuffer;
    } else {
      const byteLength = Math.max(0, length) * bpe;
      const useShared = Boolean(shared) && typeof SharedArrayBuffer !== "undefined";
      this.buffer = useShared ? new SharedArrayBuffer(byteLength) : new ArrayBuffer(byteLength);
      this.byteOffset = 0;
      this.length = Math.max(0, length);
      this.data = new Ctor(this.buffer, 0, this.length);
      this.shared = useShared;
    }
  }

  static fromValues(values, dtype = "float64", { shared = false } = {}) {
    const norm = normalizeDtype(dtype);
    const Ctor = DTYPES[norm];
    const arr = ArrayBuffer.isView(values) ? values : Array.from(values);
    const storage = new SharedStorage({ dtype: norm, length: arr.length, shared });
    if (norm === "bool") {
      for (let i = 0; i < arr.length; i++) storage.data[i] = arr[i] ? 1 : 0;
    } else {
      storage.data.set(arr);
    }
    return storage;
  }

  clone({ shared = this.shared } = {}) {
    const copy = new SharedStorage({ dtype: this.dtype, length: this.length, shared });
    copy.data.set(this.data);
    return copy;
  }

  toArray() {
    if (this.dtype === "bool") {
      return Array.from(this.data, (v) => Boolean(v));
    }
    return Array.from(this.data);
  }
}

export function createSharedColumnView(storage, { offset = 0, length = null, nullMask = null } = {}) {
  if (!(storage instanceof SharedStorage)) {
    throw new TypeError("expected SharedStorage instance");
  }
  const len = length ?? (storage.length - offset);
  return {
    storage,
    dtype: storage.dtype,
    offset,
    length: len,
    nullMask: nullMask ? new Uint8Array(nullMask) : null,
    get(i) {
      if (i < 0 || i >= len) throw new RangeError("column index out of range");
      if (this.nullMask && this.nullMask[i]) return null;
      const v = storage.data[offset + i];
      return storage.dtype === "bool" ? Boolean(v) : v;
    },
    toArray() {
      const out = new Array(len);
      for (let i = 0; i < len; i++) out[i] = this.get(i);
      return out;
    },
  };
}

export function serializeSharedStorageForTransfer(storage, { transfer = true } = {}) {
  if (!(storage instanceof SharedStorage)) {
    throw new TypeError("expected SharedStorage instance");
  }
  const isShared = typeof SharedArrayBuffer !== "undefined" && storage.buffer instanceof SharedArrayBuffer;
  const payload = {
    __pymathSharedStorage: true,
    dtype: storage.dtype,
    length: storage.length,
    byteOffset: storage.byteOffset ?? 0,
    shared: isShared,
    buffer: storage.buffer,
  };
  const transferList = !isShared && transfer && storage.buffer instanceof ArrayBuffer ? [storage.buffer] : [];
  return { payload, transferList };
}

export function hydrateSharedStorageFromTransfer(payload) {
  if (!payload || typeof payload !== "object") {
    throw new TypeError("invalid SharedStorage transfer payload");
  }
  return new SharedStorage({
    dtype: payload.dtype ?? "float64",
    length: payload.length ?? 0,
    buffer: payload.buffer ?? null,
    byteOffset: payload.byteOffset ?? 0,
    shared: Boolean(payload.shared),
  });
}

export function serializeColumnViewForTransfer(view, { transfer = true } = {}) {
  if (!view || !view.storage) {
    throw new TypeError("expected column view with backing SharedStorage");
  }
  const { payload, transferList } = serializeSharedStorageForTransfer(view.storage, { transfer });
  const nullMask = view.nullMask ? new Uint8Array(view.nullMask) : null;
  if (nullMask && transfer && nullMask.buffer instanceof ArrayBuffer) {
    transferList.push(nullMask.buffer);
  }
  return {
    payload: {
      __pymathColumnView: true,
      storage: payload,
      offset: view.offset ?? 0,
      length: view.length ?? 0,
      nullMaskBuffer: nullMask ? nullMask.buffer : null,
      nullMaskLength: nullMask ? nullMask.length : 0,
    },
    transferList,
  };
}

export function hydrateColumnViewFromTransfer(payload) {
  if (!payload || typeof payload !== "object") {
    throw new TypeError("invalid column view transfer payload");
  }
  const storage = hydrateSharedStorageFromTransfer(payload.storage);
  const nullMask = payload.nullMaskBuffer
    ? new Uint8Array(payload.nullMaskBuffer, 0, payload.nullMaskLength ?? 0)
    : null;
  return createSharedColumnView(storage, {
    offset: payload.offset ?? 0,
    length: payload.length ?? storage.length,
    nullMask,
  });
}
