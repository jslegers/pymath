/**
 * xarray-inspired labeled N-D arrays for pymath.
 * DataArray holds values + dimension names + optional coordinate labels.
 */
import { asarray, zeros, ones } from './ndarray.js';

function product(shape) {
  return shape.reduce((a, b) => a * b, 1);
}

export class DataArray {
  /**
   * @param {Array|TypedArray|NDArray} data
   * @param {object} opts
   * @param {string[]} opts.dims
   * @param {Record<string, any[]>} [opts.coords]
   * @param {object} [opts.attrs]
   * @param {string} [opts.name]
   */
  constructor(data, { dims, coords = {}, attrs = {}, name = null } = {}) {
    this._values = data?.data !== undefined && !Array.isArray(data) && !(ArrayBuffer.isView(data))
      ? data
      : (data?.shape && data?.data ? data : asarray(data));
    const flat = this._values.data ?? this._values;
    this.dims = dims ? [...dims] : ['dim_0'];
    const shape = this._values.shape ?? (Array.isArray(flat) || ArrayBuffer.isView(flat) ? [flat.length] : [0]);
    if (this.dims.length !== shape.length) {
      // allow 1-D default
      if (shape.length === 1 && this.dims.length === 1) {
        /* ok */
      } else if (product(shape) === (flat.length ?? flat.size)) {
        /* trust dims if product matches */
      } else {
        throw new RangeError(`dims length ${this.dims.length} != rank ${shape.length}`);
      }
    }
    this.shape = shape.length ? shape : [flat.length];
    this.coords = { ...coords };
    for (const d of this.dims) {
      if (!this.coords[d]) {
        this.coords[d] = Array.from({ length: this.shape[this.dims.indexOf(d)] }, (_, i) => i);
      }
    }
    this.attrs = { ...attrs };
    this.name = name;
  }

  get values() {
    return this._values.data ?? this._values;
  }

  get size() {
    return product(this.shape);
  }

  get ndim() {
    return this.dims.length;
  }

  sel(indexers = {}) {
    // label-based selection along one or more dims (exact match)
    let data = Array.from(this.values);
    let shape = [...this.shape];
    let dims = [...this.dims];
    let coords = { ...this.coords };
    for (const [dim, label] of Object.entries(indexers)) {
      const axis = dims.indexOf(dim);
      if (axis < 0) throw new Error(`dimension ${dim} not found`);
      const labels = coords[dim];
      const idx = labels.indexOf(label);
      if (idx < 0) throw new Error(`label ${label} not found in ${dim}`);
      data = sliceAxis(data, shape, axis, idx, idx + 1);
      shape.splice(axis, 1);
      dims.splice(axis, 1);
      delete coords[dim];
      // shrink remaining coords is implicit via shape
    }
    return new DataArray(data, { dims: dims.length ? dims : ['dim_0'], coords, attrs: this.attrs, name: this.name });
  }

  isel(indexers = {}) {
    let data = Array.from(this.values);
    let shape = [...this.shape];
    let dims = [...this.dims];
    let coords = { ...this.coords };
    // process axes from highest to lowest so indices stay valid
    const axes = Object.entries(indexers)
      .map(([dim, i]) => [dims.indexOf(dim), dim, i])
      .filter(([a]) => a >= 0)
      .sort((a, b) => b[0] - a[0]);
    for (const [axis, dim, i] of axes) {
      data = sliceAxis(data, shape, axis, i, i + 1);
      shape.splice(axis, 1);
      dims.splice(axis, 1);
      delete coords[dim];
    }
    return new DataArray(data, { dims: dims.length ? dims : ['dim_0'], coords, attrs: this.attrs, name: this.name });
  }

  mean(dim) {
    return this._reduce(dim, (arr) => arr.reduce((a, b) => a + b, 0) / arr.length);
  }

  sum(dim) {
    return this._reduce(dim, (arr) => arr.reduce((a, b) => a + b, 0));
  }

  _reduce(dim, reducer) {
    if (dim == null) {
      const v = Array.from(this.values);
      return reducer(v);
    }
    const axis = this.dims.indexOf(dim);
    if (axis < 0) throw new Error(`dimension ${dim} not found`);
    const shape = this.shape;
    const data = Array.from(this.values);
    const outShape = shape.filter((_, i) => i !== axis);
    const outLen = product(outShape.length ? outShape : [1]);
    const out = new Float64Array(outLen);
    const n = shape[axis];
    const strideAfter = product(shape.slice(axis + 1));
    const outer = product(shape.slice(0, axis));
    for (let o = 0; o < outer; o++) {
      for (let inner = 0; inner < strideAfter; inner++) {
        const chunk = [];
        for (let k = 0; k < n; k++) {
          chunk.push(data[o * n * strideAfter + k * strideAfter + inner]);
        }
        out[o * strideAfter + inner] = reducer(chunk);
      }
    }
    const dims = this.dims.filter((d) => d !== dim);
    const coords = { ...this.coords };
    delete coords[dim];
    return new DataArray(out, { dims: dims.length ? dims : ['dim_0'], coords, attrs: this.attrs, name: this.name });
  }

  rename(mapping) {
    const dims = this.dims.map((d) => mapping[d] ?? d);
    const coords = {};
    for (const [k, v] of Object.entries(this.coords)) {
      coords[mapping[k] ?? k] = v;
    }
    return new DataArray(this.values, { dims, coords, attrs: this.attrs, name: this.name });
  }

  toObject() {
    return {
      dims: this.dims,
      shape: this.shape,
      coords: this.coords,
      attrs: this.attrs,
      name: this.name,
      data: Array.from(this.values),
    };
  }
}

function sliceAxis(data, shape, axis, start, end) {
  // extract [start, end) along axis from row-major flat array
  const out = [];
  const ndim = shape.length;
  const indices = new Array(ndim).fill(0);
  function rec(dim) {
    if (dim === ndim) {
      let offset = 0;
      for (let d = 0; d < ndim; d++) {
        offset = offset * shape[d] + indices[d];
      }
      out.push(data[offset]);
      return;
    }
    if (dim === axis) {
      for (let i = start; i < end; i++) {
        indices[dim] = i;
        rec(dim + 1);
      }
    } else {
      for (let i = 0; i < shape[dim]; i++) {
        indices[dim] = i;
        rec(dim + 1);
      }
    }
  }
  rec(0);
  return out;
}

export function DataArray_from(data, dims, coords) {
  return new DataArray(data, { dims, coords });
}

export const xarray = Object.freeze({
  DataArray,
  zeros: (dims, shape, coords) => new DataArray(zeros(shape), { dims, coords }),
  ones: (dims, shape, coords) => new DataArray(ones(shape), { dims, coords }),
});

export default xarray;
