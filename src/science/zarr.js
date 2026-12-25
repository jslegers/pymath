/**
 * Zarr-inspired chunked array store for pymath (in-memory / Map-backed).
 * Supports create, get/set chunk, and simple toArray assembly.
 * Not a full Zarr V2/V3 codec pipeline — focuses on chunk layout semantics.
 */

function product(shape) {
  return shape.reduce((a, b) => a * b, 1);
}

function chunkIndexFor(shape, chunks, flatIndex) {
  // map linear element index to chunk multi-index + offset within chunk
  const ndim = shape.length;
  const coords = new Array(ndim);
  let rem = flatIndex;
  for (let d = ndim - 1; d >= 0; d--) {
    coords[d] = rem % shape[d];
    rem = Math.floor(rem / shape[d]);
  }
  const cidx = coords.map((c, d) => Math.floor(c / chunks[d]));
  const offsets = coords.map((c, d) => c % chunks[d]);
  return { cidx, offsets };
}

export class MemoryStore {
  constructor() {
    this.map = new Map();
  }
  get(key) {
    return this.map.get(key);
  }
  set(key, value) {
    this.map.set(key, value);
  }
  has(key) {
    return this.map.has(key);
  }
  delete(key) {
    return this.map.delete(key);
  }
  keys() {
    return [...this.map.keys()];
  }
}

export class ZarrArray {
  /**
   * @param {object} meta
   * @param {number[]} meta.shape
   * @param {number[]} meta.chunks
   * @param {string} [meta.dtype]
   * @param {MemoryStore} [meta.store]
   * @param {string} [meta.path]
   * @param {number} [meta.fill_value]
   */
  constructor({ shape, chunks, dtype = 'float64', store = null, path = 'arr', fill_value = 0, compressor = 'bytes', filters = [] } = {}) {
    if (!shape?.length) throw new RangeError('shape required');
    this.shape = shape.map(Number);
    this.chunks = (chunks ?? this.shape).map(Number);
    if (this.chunks.length !== this.shape.length) throw new RangeError('chunks rank must match shape');
    this.dtype = dtype;
    this.store = store ?? new MemoryStore();
    this.path = path;
    this.fill_value = fill_value;
    this.compressor = compressor;
    this.filters = filters;
    this.attrs = {};
    // write zarray metadata
    this.store.set(`${path}/.zarray`, JSON.stringify({
      shape: this.shape,
      chunks: this.chunks,
      dtype: this.dtype,
      fill_value: this.fill_value,
      order: 'C',
      zarr_format: 2,
      compressor: this.compressor,
      filters: this.filters,
    }));
  }

  _chunkKey(cidx) {
    return `${this.path}/${cidx.join('.')}`;
  }

  _numChunks() {
    return this.shape.map((s, i) => Math.ceil(s / this.chunks[i]));
  }

  _chunkShape(cidx) {
    return this.chunks.map((c, d) => {
      const start = cidx[d] * c;
      return Math.min(c, this.shape[d] - start);
    });
  }

  getChunk(cidx) {
    const key = this._chunkKey(cidx);
    if (this.store.has(key)) return this.store.get(key);
    const size = product(this._chunkShape(cidx));
    return new Float64Array(size).fill(this.fill_value);
  }

  setChunk(cidx, data) {
    const size = product(this._chunkShape(cidx));
    const buf = data instanceof Float64Array ? data : Float64Array.from(data);
    if (buf.length !== size) throw new RangeError(`chunk size ${buf.length} != ${size}`);
    this.store.set(this._chunkKey(cidx), buf);
  }

  async setChunkEncoded(cidx, data) {
    const { encodePipeline } = await import('./zarr_codecs.js');
    const size = product(this._chunkShape(cidx));
    const buf = data instanceof Float64Array ? data : Float64Array.from(data);
    if (buf.length !== size) throw new RangeError(`chunk size ${buf.length} != ${size}`);
    const encoded = await encodePipeline(buf, { filters: this.filters, compressor: this.compressor });
    this.store.set(this._chunkKey(cidx), encoded);
  }

  async getChunkDecoded(cidx) {
    const { decodePipeline } = await import('./zarr_codecs.js');
    const key = this._chunkKey(cidx);
    if (!this.store.has(key)) {
      const size = product(this._chunkShape(cidx));
      return new Float64Array(size).fill(this.fill_value);
    }
    const raw = this.store.get(key);
    if (raw instanceof Float64Array) return raw;
    return decodePipeline(raw, { filters: this.filters, compressor: this.compressor });
  }

  /** Read a single scalar by multi-index. */
  get(...indices) {
    if (indices.length !== this.shape.length) throw new RangeError('index rank mismatch');
    const cidx = indices.map((i, d) => Math.floor(i / this.chunks[d]));
    const offsets = indices.map((i, d) => i % this.chunks[d]);
    const chunk = this.getChunk(cidx);
    const cshape = this._chunkShape(cidx);
    let offset = 0;
    for (let d = 0; d < cshape.length; d++) {
      offset = offset * cshape[d] + offsets[d];
    }
    return chunk[offset];
  }

  set(indices, value) {
    if (indices.length !== this.shape.length) throw new RangeError('index rank mismatch');
    const cidx = indices.map((i, d) => Math.floor(i / this.chunks[d]));
    const offsets = indices.map((i, d) => i % this.chunks[d]);
    const chunk = Float64Array.from(this.getChunk(cidx));
    const cshape = this._chunkShape(cidx);
    let offset = 0;
    for (let d = 0; d < cshape.length; d++) {
      offset = offset * cshape[d] + offsets[d];
    }
    chunk[offset] = value;
    this.setChunk(cidx, chunk);
  }

  /** Assemble full dense array (row-major). */
  toArray() {
    const out = new Float64Array(product(this.shape));
    const nChunks = this._numChunks();
    const totalChunks = product(nChunks);
    for (let linear = 0; linear < totalChunks; linear++) {
      const cidx = [];
      let rem = linear;
      for (let d = nChunks.length - 1; d >= 0; d--) {
        cidx[d] = rem % nChunks[d];
        rem = Math.floor(rem / nChunks[d]);
      }
      const chunk = this.getChunk(cidx);
      const cshape = this._chunkShape(cidx);
      const csize = product(cshape);
      for (let ci = 0; ci < csize; ci++) {
        const local = [];
        let r = ci;
        for (let d = cshape.length - 1; d >= 0; d--) {
          local[d] = r % cshape[d];
          r = Math.floor(r / cshape[d]);
        }
        const global = local.map((o, d) => cidx[d] * this.chunks[d] + o);
        let goff = 0;
        for (let d = 0; d < this.shape.length; d++) {
          goff = goff * this.shape[d] + global[d];
        }
        out[goff] = chunk[ci];
      }
    }
    return out;
  }

  /** Write dense data into chunks. */
  fromArray(data) {
    const flat = data instanceof Float64Array ? data : Float64Array.from(data);
    if (flat.length !== product(this.shape)) throw new RangeError('data size mismatch');
    const nChunks = this._numChunks();
    const totalChunks = product(nChunks);
    for (let linear = 0; linear < totalChunks; linear++) {
      const cidx = [];
      let rem = linear;
      for (let d = nChunks.length - 1; d >= 0; d--) {
        cidx[d] = rem % nChunks[d];
        rem = Math.floor(rem / nChunks[d]);
      }
      const cshape = this._chunkShape(cidx);
      const buf = new Float64Array(product(cshape));
      for (let ci = 0; ci < buf.length; ci++) {
        const local = [];
        let r = ci;
        for (let d = cshape.length - 1; d >= 0; d--) {
          local[d] = r % cshape[d];
          r = Math.floor(r / cshape[d]);
        }
        const global = local.map((o, d) => cidx[d] * this.chunks[d] + o);
        let goff = 0;
        for (let d = 0; d < this.shape.length; d++) {
          goff = goff * this.shape[d] + global[d];
        }
        buf[ci] = flat[goff];
      }
      this.setChunk(cidx, buf);
    }
    return this;
  }
}

export function create(shape, { chunks, dtype, store, path, fill_value } = {}) {
  return new ZarrArray({ shape, chunks, dtype, store, path, fill_value });
}

export function open_array(store, path = 'arr') {
  const meta = JSON.parse(store.get(`${path}/.zarray`));
  return new ZarrArray({ ...meta, store, path });
}

export const zarr = Object.freeze({ create, open_array, ZarrArray, MemoryStore });

export default zarr;
