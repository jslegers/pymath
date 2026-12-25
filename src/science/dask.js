/**
 * Dask-inspired lazy / chunked array graphs for pymath.
 * Tasks are pure functions over chunk values; compute() materializes.
 */
import { ZarrArray, MemoryStore } from './zarr.js';

let taskId = 0;
function tid(prefix = 't') {
  return `${prefix}${++taskId}`;
}

export class Delayed {
  constructor(key, dsk) {
    this.key = key;
    this.dsk = dsk;
  }
  compute() {
    return compute(this.dsk, this.key);
  }
}

export function delayed(fn, ...args) {
  const key = tid('delayed');
  const dsk = { [key]: () => fn(...args.map((a) => (a instanceof Delayed ? a.compute() : a))) };
  // merge child graphs
  for (const a of args) {
    if (a instanceof Delayed) Object.assign(dsk, a.dsk);
  }
  return new Delayed(key, dsk);
}

export function compute(dsk, key) {
  const cache = new Map();
  function run(k) {
    if (cache.has(k)) return cache.get(k);
    const node = dsk[k];
    if (typeof node === 'function') {
      const v = node();
      cache.set(k, v);
      return v;
    }
    if (globalThis.Array.isArray(node)) {
      const [fn, ...args] = node;
      const v = fn(...args.map((a) => (typeof a === 'string' && dsk[a] !== undefined ? run(a) : a)));
      cache.set(k, v);
      return v;
    }
    cache.set(k, node);
    return node;
  }
  return run(key);
}

/**
 * Chunked array with a task graph. Chunks are stored under keys.
 */
export class Array {
  constructor(shape, chunks, dsk, name, numblocks) {
    this.shape = shape;
    this.chunks = chunks; // tuple of tuple of chunk sizes per dim — simplified: uniform chunk size array
    this.dsk = dsk;
    this.name = name;
    this.numblocks = numblocks;
  }

  static fromArray(data, chunkShape) {
    const flat = data instanceof Float64Array ? data : Float64Array.from(data);
    // assume 1-D for simplicity, or 2-D row chunks
    const shape = globalThis.Array.isArray(data?.shape) ? data.shape : [flat.length];
    if (shape.length === 1) {
      const cs = chunkShape?.[0] ?? Math.min(1024, shape[0]);
      const nblocks = Math.ceil(shape[0] / cs);
      const name = tid('array');
      const dsk = {};
      const chunks = [];
      for (let i = 0; i < nblocks; i++) {
        const start = i * cs;
        const end = Math.min(shape[0], start + cs);
        const key = `${name}-${i}`;
        const slice = flat.slice(start, end);
        dsk[key] = slice;
        chunks.push(end - start);
      }
      return new Array(shape, [chunks], dsk, name, [nblocks]);
    }
    // 2-D: chunk by rows
    const [rows, cols] = shape;
    const br = chunkShape?.[0] ?? Math.min(64, rows);
    const nblocks = Math.ceil(rows / br);
    const name = tid('array2d');
    const dsk = {};
    const chunkRows = [];
    for (let i = 0; i < nblocks; i++) {
      const start = i * br;
      const end = Math.min(rows, start + br);
      const key = `${name}-${i}`;
      const slice = flat.slice(start * cols, end * cols);
      dsk[key] = { data: slice, rows: end - start, cols };
      chunkRows.push(end - start);
    }
    return new Array(shape, [chunkRows, [cols]], dsk, name, [nblocks, 1]);
  }

  map(fn) {
    const name = tid('map');
    const dsk = { ...this.dsk };
    const n = this.numblocks[0];
    for (let i = 0; i < n; i++) {
      const src = `${this.name}-${i}`;
      const dst = `${name}-${i}`;
      dsk[dst] = () => {
        const chunk = compute(this.dsk, src);
        if (chunk?.data) {
          return { data: Float64Array.from(chunk.data, fn), rows: chunk.rows, cols: chunk.cols };
        }
        return Float64Array.from(chunk, fn);
      };
    }
    return new Array(this.shape, this.chunks, dsk, name, this.numblocks);
  }

  sum() {
    const name = tid('sum');
    const dsk = { ...this.dsk };
    const partials = [];
    for (let i = 0; i < this.numblocks[0]; i++) {
      const src = `${this.name}-${i}`;
      const p = `${name}-p${i}`;
      partials.push(p);
      dsk[p] = () => {
        const chunk = compute(this.dsk, src);
        const data = chunk?.data ?? chunk;
        let s = 0;
        for (let j = 0; j < data.length; j++) s += data[j];
        return s;
      };
    }
    dsk[name] = () => partials.reduce((acc, k) => acc + compute(dsk, k), 0);
    return new Delayed(name, dsk);
  }

  mean() {
    const total = this.sum();
    const n = this.shape.reduce((a, b) => a * b, 1);
    return delayed((s) => s / n, total);
  }

  compute() {
    // materialize full array
    if (this.shape.length === 1) {
      const parts = [];
      for (let i = 0; i < this.numblocks[0]; i++) {
        parts.push(compute(this.dsk, `${this.name}-${i}`));
      }
      const out = new Float64Array(this.shape[0]);
      let o = 0;
      for (const p of parts) {
        const data = p?.data ?? p;
        out.set(data, o);
        o += data.length;
      }
      return out;
    }
    // 2-D row chunks
    const [rows, cols] = this.shape;
    const out = new Float64Array(rows * cols);
    let r = 0;
    for (let i = 0; i < this.numblocks[0]; i++) {
      const chunk = compute(this.dsk, `${this.name}-${i}`);
      out.set(chunk.data, r * cols);
      r += chunk.rows;
    }
    return out;
  }

  /** Persist chunks into a Zarr array. */
  to_zarr(store = null, path = 'dask') {
    const dense = this.compute();
    const z = new ZarrArray({
      shape: this.shape,
      chunks: this.shape.length === 1
        ? [this.chunks[0][0] ?? this.shape[0]]
        : [this.chunks[0][0] ?? this.shape[0], this.shape[1]],
      store: store ?? new MemoryStore(),
      path,
    });
    z.fromArray(dense);
    return z;
  }
}

export function from_array(data, chunks) {
  return Array.fromArray(data, chunks);
}

export const dask = Object.freeze({
  array: { from_array, Array },
  delayed,
  compute,
  Delayed,
});

export default dask;
