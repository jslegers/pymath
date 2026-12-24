/** NumPy-inspired dense n-dimensional arrays backed by Float64Array. */
const product = xs => xs.reduce((a, b) => a * b, 1);
const shapeOf = value => {
  if (!Array.isArray(value) && !ArrayBuffer.isView(value)) return [];
  const n = value.length;
  if (!n) return [0];
  const child = shapeOf(value[0]);
  for (let i = 1; i < n; i++) {
    const s = shapeOf(value[i]);
    if (s.length !== child.length || s.some((v, j) => v !== child[j])) throw new RangeError('array must be rectangular');
  }
  return [n, ...child];
};
const flatten = (v, out = []) => {
  if (Array.isArray(v) || ArrayBuffer.isView(v)) for (const x of v) flatten(x, out);
  else out.push(Number(v));
  return out;
};
const stridesOf = shape => shape.map((_, i) => product(shape.slice(i + 1)));
const normalizeAxis = (axis, ndim) => {
  if (axis === undefined || axis === null) return null;
  const a = axis < 0 ? axis + ndim : axis;
  if (!Number.isInteger(a) || a < 0 || a >= ndim) throw new RangeError('axis out of bounds');
  return a;
};
const broadcastShape = (a, b) => {
  const n = Math.max(a.length, b.length), out = Array(n);
  for (let i = 0; i < n; i++) {
    const x = a[a.length - n + i] ?? 1, y = b[b.length - n + i] ?? 1;
    if (x !== y && x !== 1 && y !== 1) throw new RangeError('operands could not be broadcast together');
    out[i] = Math.max(x, y);
  }
  return out;
};
const coords = (flat, shape) => {
  const st = stridesOf(shape), c = Array(shape.length);
  for (let i = 0; i < shape.length; i++) c[i] = Math.floor(flat / st[i]) % shape[i];
  return c;
};
const flatIndex = (c, shape) => c.reduce((n, v, i) => n + v * stridesOf(shape)[i], 0);
const nested = (data, shape, offset = { i: 0 }) => {
  if (!shape.length) return data[offset.i++];
  return Array.from({ length: shape[0] }, () => nested(data, shape.slice(1), offset));
};

export class NDArray {
  constructor(data, shape) {
    const values = data instanceof Float64Array ? data : Float64Array.from(data, Number);
    this.shape = Object.freeze([...shape]);
    this.ndim = shape.length;
    this.size = product(shape);
    if (shape.some(x => !Number.isInteger(x) || x < 0) || values.length !== this.size) throw new RangeError('data length does not match shape');
    this.data = values;
  }
  static array(value) { const shape = shapeOf(value); return new NDArray(flatten(value), shape); }
  static from(value, shape) { return new NDArray(flatten(value), shape ?? [value.length]); }
  static zeros(shape) { shape = dims(shape); return new NDArray(new Float64Array(product(shape)), shape); }
  static ones(shape) { shape = dims(shape); return new NDArray(new Float64Array(product(shape)).fill(1), shape); }
  static full(shape, fillValue) { shape = dims(shape); return new NDArray(new Float64Array(product(shape)).fill(Number(fillValue)), shape); }
  static arange(start, stop, step = 1) {
    if (stop === undefined) { stop = start; start = 0; }
    if (!Number.isFinite(step) || step === 0) throw new RangeError('step must be finite and non-zero');
    const n = Math.max(0, Math.ceil((stop - start) / step));
    return new NDArray(Float64Array.from({ length: n }, (_, i) => start + i * step), [n]);
  }
  static linspace(start, stop, num = 50, endpoint = true) {
    if (!Number.isInteger(num) || num < 0) throw new RangeError('num must be a non-negative integer');
    const den = endpoint ? Math.max(1, num - 1) : Math.max(1, num);
    return new NDArray(Float64Array.from({ length: num }, (_, i) => num === 1 ? start : start + (stop - start) * i / den), [num]);
  }
  static eye(n, m = n, k = 0) { const a = new Float64Array(n * m); for (let i = 0; i < n; i++) { const j = i + k; if (j >= 0 && j < m) a[i * m + j] = 1; } return new NDArray(a, [n, m]); }
  toArray() { return nested(this.data, this.shape); }
  tolist() { return this.toArray(); }
  item() { if (this.size !== 1) throw new RangeError('item() requires exactly one element'); return this.data[0]; }
  get(...indices) { if (indices.length !== this.ndim) throw new RangeError('one index is required per dimension'); const st = stridesOf(this.shape); let i = 0; indices.forEach((v, d) => { if (!Number.isInteger(v) || v < 0 || v >= this.shape[d]) throw new RangeError('index out of bounds'); i += v * st[d]; }); return this.data[i]; }
  reshape(...requested) { let shape = requested.length === 1 && Array.isArray(requested[0]) ? [...requested[0]] : requested; const neg = shape.indexOf(-1); if (neg !== -1) { if (shape.lastIndexOf(-1) !== neg) throw new RangeError('only one inferred dimension is allowed'); const known = product(shape.filter(x => x !== -1)); if (!known || this.size % known) throw new RangeError('cannot reshape array'); shape[neg] = this.size / known; } if (product(shape) !== this.size) throw new RangeError('cannot reshape array'); return new NDArray(this.data.slice(), shape); }
  transpose(...axes) { if (!axes.length) axes = this.shape.map((_, i) => this.ndim - 1 - i); if (axes.length === 1 && Array.isArray(axes[0])) axes = axes[0]; if (axes.length !== this.ndim || new Set(axes).size !== this.ndim || axes.some(x => !Number.isInteger(x) || x < 0 || x >= this.ndim)) throw new RangeError('invalid axes'); const shape = axes.map(i => this.shape[i]), out = new Float64Array(this.size); for (let i = 0; i < this.size; i++) { const old = coords(i, shape), c = Array(this.ndim); axes.forEach((axis, j) => c[axis] = old[j]); out[i] = this.data[flatIndex(c, this.shape)]; } return new NDArray(out, shape); }
  sum(axis) { return reduce(this, axis, (a, b) => a + b, 0); }
  mean(axis) { return reduce(this, axis, (a, b) => a + b, 0, true); }
  min(axis) { return reduce(this, axis, Math.min, Infinity); }
  max(axis) { return reduce(this, axis, Math.max, -Infinity); }
  std(axis, ddof = 0) { const m = this.mean(axis); if (axis == null) return Math.sqrt(this.data.reduce((s, x) => s + (x - m) ** 2, 0) / (this.size - ddof)); return mapReduceStd(this, axis, m, ddof); }
  map(fn) { return new NDArray(Float64Array.from(this.data, fn), this.shape); }
  [Symbol.iterator]() { return this.toArray()[Symbol.iterator](); }
}
function dims(s) { const a = Array.isArray(s) ? s : [s]; if (a.some(x => !Number.isInteger(x) || x < 0)) throw new RangeError('invalid shape'); return a; }
function reduce(a, axis, fn, initial, average = false) {
  const ax = normalizeAxis(axis, a.ndim);
  if (ax === null) { const v = a.data.reduce(fn, initial); return average ? v / a.size : v; }
  const shape = a.shape.filter((_, i) => i !== ax), out = new Float64Array(product(shape)); out.fill(initial);
  const count = a.shape[ax];
  for (let i = 0; i < a.size; i++) { const c = coords(i, a.shape); c.splice(ax, 1); const j = shape.length ? flatIndex(c, shape) : 0; out[j] = fn(out[j], a.data[i]); }
  if (average) for (let i = 0; i < out.length; i++) out[i] /= count;
  return shape.length ? new NDArray(out, shape) : out[0];
}
function mapReduceStd(a, axis, mean, ddof) { const ax = normalizeAxis(axis, a.ndim), shape = a.shape.filter((_, i) => i !== ax), out = new Float64Array(product(shape)); for (let i = 0; i < a.size; i++) { const c = coords(i, a.shape), j = (c.splice(ax, 1), shape.length ? flatIndex(c, shape) : 0), d = a.data[i] - mean.data[j]; out[j] += d * d; } for (let i = 0; i < out.length; i++) out[i] = Math.sqrt(out[i] / (a.shape[ax] - ddof)); return shape.length ? new NDArray(out, shape) : out[0]; }
export function asarray(x) { return x instanceof NDArray ? x : NDArray.array(x); }
function binary(a, b, fn) { a = asarray(a); b = asarray(b); const shape = broadcastShape(a.shape, b.shape), out = new Float64Array(product(shape)); const sa = stridesOf(a.shape), sb = stridesOf(b.shape), padA = shape.length - a.ndim, padB = shape.length - b.ndim; for (let i = 0; i < out.length; i++) { const c = coords(i, shape); let ia = 0, ib = 0; for (let d = 0; d < shape.length; d++) { if (d >= padA && a.shape[d - padA] !== 1) ia += c[d] * sa[d - padA]; if (d >= padB && b.shape[d - padB] !== 1) ib += c[d] * sb[d - padB]; } out[i] = fn(a.data[ia], b.data[ib]); } return new NDArray(out, shape); }
const unary = fn => x => asarray(x).map(fn);
export const add = (a, b) => binary(a, b, (x, y) => x + y);
export const subtract = (a, b) => binary(a, b, (x, y) => x - y);
export const multiply = (a, b) => binary(a, b, (x, y) => x * y);
export const divide = (a, b) => binary(a, b, (x, y) => x / y);
export const power = (a, b) => binary(a, b, Math.pow);
export const maximum = (a, b) => binary(a, b, Math.max);
export const minimum = (a, b) => binary(a, b, Math.min);
export const exp = unary(Math.exp), log = unary(Math.log), sqrt = unary(Math.sqrt), sin = unary(Math.sin), cos = unary(Math.cos), tan = unary(Math.tan), abs = unary(Math.abs), floor = unary(Math.floor), ceil = unary(Math.ceil), round = unary(Math.round), negative = unary(x => -x);
export function dot(a, b) { return matmul(a, b); }
export function matmul(a, b) { a = asarray(a); b = asarray(b); if (a.ndim !== 2 || b.ndim !== 2 || a.shape[1] !== b.shape[0]) throw new RangeError('matmul currently requires compatible 2-D arrays'); const [m, k] = a.shape, n = b.shape[1], out = new Float64Array(m * n); for (let i = 0; i < m; i++) for (let p = 0; p < k; p++) { const v = a.data[i * k + p]; for (let j = 0; j < n; j++) out[i * n + j] += v * b.data[p * n + j]; } return new NDArray(out, [m, n]); }
export function sum(x, axis) { return asarray(x).sum(axis); }
export function mean(x, axis) { return asarray(x).mean(axis); }
export function std(x, axis, ddof = 0) { return asarray(x).std(axis, ddof); }
export function min(x, axis) { return asarray(x).min(axis); }
export function max(x, axis) { return asarray(x).max(axis); }
export function array(x) { return NDArray.array(x); }
export const zeros = shape => NDArray.zeros(shape), ones = shape => NDArray.ones(shape), full = (shape, value) => NDArray.full(shape, value), arange = (...args) => NDArray.arange(...args), linspace = (...args) => NDArray.linspace(...args), eye = (...args) => NDArray.eye(...args);
export const numpy = Object.freeze({ NDArray, array, asarray, zeros, ones, full, arange, linspace, eye, add, subtract, multiply, divide, power, maximum, minimum, exp, log, sqrt, sin, cos, tan, abs, floor, ceil, round, negative, sum, mean, std, min, max, dot, matmul });
export default numpy;
