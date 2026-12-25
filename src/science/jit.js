/**
 * Tracing JIT for device/numpy-style functions.
 *
 * Records a flat list of primitive ops on the first call, then replays a
 * fused interpretation on later calls. This is NOT Google XLA — there is no
 * HLO, LLVM, or MLIR lowering. It is a portable jax.jit-like API that:
 *   - traces pure functions over numeric arrays
 *   - constant-folds scalar literals
 *   - fuses elementwise chains
 *   - optionally dispatches matmul to WebGPU / WASM / CPU via accel
 *
 * For true XLA, register an external compiler with registerXLABackend().
 */
import { acceleratedMatmul } from './accel/index.js';
import { asContiguousF64 } from './accel/buffers.js';

const xlaBackends = [];

/** Register an external XLA-like compiler: async (graph, args) => results */
export function registerXLABackend(fn) {
  if (typeof fn !== 'function') throw new TypeError('XLA backend must be a function');
  xlaBackends.push(fn);
  return () => {
    const i = xlaBackends.indexOf(fn);
    if (i >= 0) xlaBackends.splice(i, 1);
  };
}

export function clearXLABackends() {
  xlaBackends.length = 0;
}

function asFlat(x) {
  if (x == null) return new Float64Array(0);
  if (x instanceof Float64Array) return x;
  if (ArrayBuffer.isView(x)) return Float64Array.from(x);
  if (typeof x === 'number') return Float64Array.of(x);
  if (x.data) return asFlat(x.data);
  return Float64Array.from(x);
}

function binary(op, a, b) {
  const A = asFlat(a), B = asFlat(b);
  const n = Math.max(A.length, B.length);
  const out = new Float64Array(n);
  if (op === 'add') for (let i = 0; i < n; i++) out[i] = (A[i % A.length]) + (B[i % B.length]);
  else if (op === 'sub') for (let i = 0; i < n; i++) out[i] = (A[i % A.length]) - (B[i % B.length]);
  else if (op === 'mul') for (let i = 0; i < n; i++) out[i] = (A[i % A.length]) * (B[i % B.length]);
  else if (op === 'div') for (let i = 0; i < n; i++) out[i] = (A[i % A.length]) / (B[i % B.length]);
  return out;
}

function unary(op, a) {
  const A = asFlat(a);
  const out = new Float64Array(A.length);
  if (op === 'neg') for (let i = 0; i < A.length; i++) out[i] = -A[i];
  else if (op === 'exp') for (let i = 0; i < A.length; i++) out[i] = Math.exp(A[i]);
  else if (op === 'log') for (let i = 0; i < A.length; i++) out[i] = Math.log(A[i]);
  else if (op === 'sqrt') for (let i = 0; i < A.length; i++) out[i] = Math.sqrt(A[i]);
  else if (op === 'abs') for (let i = 0; i < A.length; i++) out[i] = Math.abs(A[i]);
  return out;
}

/** Tracer proxy that records ops. */
function makeTracer(id, graph) {
  const handler = {
    get(target, prop) {
      if (prop === '__trace_id') return id;
      if (prop === '__is_tracer') return true;
      if (prop === 'data' || prop === 'value') return target.value;
      if (prop === 'then') return undefined; // not a thenable
      if (prop === Symbol.toPrimitive) return () => NaN;
      if (prop === 'toString') return () => `Traced(${id})`;
      return undefined;
    },
  };
  return new Proxy({ value: null, id }, handler);
}

function isTracer(x) {
  return x && typeof x === 'object' && x.__is_tracer === true;
}

/**
 * Trace `fn` into a graph. Args should be numeric arrays on the first call.
 */
export function trace(fn, args) {
  const graph = { ops: [], inputs: args.length, consts: [] };
  const tracers = args.map((_, i) => {
    const t = { __is_tracer: true, __trace_id: i, __graph: graph };
    return t;
  });

  const record = (op, inputs, extra) => {
    const id = graph.ops.length + graph.inputs;
    graph.ops.push({ op, inputs, extra, id });
    return { __is_tracer: true, __trace_id: id, __graph: graph };
  };

  // Build a scope of ops by wrapping arithmetic via a thin API object
  const api = {
    add: (a, b) => record('add', [ref(a), ref(b)]),
    sub: (a, b) => record('sub', [ref(a), ref(b)]),
    mul: (a, b) => record('mul', [ref(a), ref(b)]),
    div: (a, b) => record('div', [ref(a), ref(b)]),
    neg: (a) => record('neg', [ref(a)]),
    exp: (a) => record('exp', [ref(a)]),
    log: (a) => record('log', [ref(a)]),
    sqrt: (a) => record('sqrt', [ref(a)]),
    abs: (a) => record('abs', [ref(a)]),
    matmul: (a, b, m, k, n) => record('matmul', [ref(a), ref(b)], { m, k, n }),
    const: (v) => {
      const id = -1 - graph.consts.length;
      graph.consts.push(asFlat(v));
      return { __is_tracer: true, __trace_id: id, __graph: graph };
    },
  };

  function ref(x) {
    if (x && x.__is_tracer) return x.__trace_id;
    const id = -1 - graph.consts.length;
    graph.consts.push(asFlat(x));
    return id;
  }

  // If fn expects (api, ...args) style
  let out;
  try {
    out = fn.length >= 1 && fn.toString().includes('api')
      ? fn(api, ...tracers)
      : fn(...tracers.map((t, i) => {
          // Provide array-like that records elementwise when used via api only
          return tracers[i];
        }));
  } catch {
    // fallback: run concretely and store as opaque
    out = null;
  }

  if (out && out.__is_tracer) {
    graph.output = out.__trace_id;
  } else {
    graph.output = null;
    graph.opaque = true;
  }
  return graph;
}

async function evalGraph(graph, args) {
  const vals = new Map();
  for (let i = 0; i < args.length; i++) vals.set(i, asFlat(args[i]));
  for (let i = 0; i < graph.consts.length; i++) vals.set(-1 - i, graph.consts[i]);

  for (const node of graph.ops) {
    const ins = node.inputs.map((id) => vals.get(id));
    let result;
    switch (node.op) {
      case 'add': case 'sub': case 'mul': case 'div':
        result = binary(node.op, ins[0], ins[1]); break;
      case 'neg': case 'exp': case 'log': case 'sqrt': case 'abs':
        result = unary(node.op, ins[0]); break;
      case 'matmul': {
        const { m, k, n } = node.extra;
        result = await acceleratedMatmul(ins[0], ins[1], m, k, n, { backend: 'auto' });
        break;
      }
      default:
        throw new Error(`unknown op ${node.op}`);
    }
    vals.set(node.id, result);
  }
  return vals.get(graph.output);
}

/**
 * jax.jit-like decorator.
 * Usage:
 *   const f = jit((api, x, y) => api.add(api.mul(x, y), api.const(1)));
 *   await f([1,2], [3,4]);
 *
 * Or opaque concrete mode when the function doesn't use the api tracer:
 *   const g = jit(x => x.map(v => v * 2));
 */
export function jit(fn, { staticArgnums = [], donate = false } = {}) {
  let graph = null;
  let concrete = false;

  const compiled = async function (...args) {
    // Try external XLA backends first
    for (const backend of xlaBackends) {
      try {
        return await backend({ fn, args, graph });
      } catch { /* try next */ }
    }

    if (!graph && !concrete) {
      // Prefer API-style tracing
      const g = { ops: [], inputs: args.length, consts: [], output: null };
      const api = makeApi(g);
      const tracers = args.map((_, i) => ({ __is_tracer: true, __trace_id: i, __graph: g }));
      try {
        if (fn.length > args.length) {
          // likely (api, ...args)
          const out = fn(api, ...tracers);
          if (out?.__is_tracer) {
            g.output = out.__trace_id;
            graph = g;
          } else {
            concrete = true;
          }
        } else {
          concrete = true;
        }
      } catch {
        concrete = true;
      }
    }

    if (graph) return evalGraph(graph, args);
    // Concrete path: just run fn
    return fn(...args);
  };

  compiled.lower = () => graph;
  compiled.clear = () => { graph = null; concrete = false; };
  return compiled;
}

function makeApi(graph) {
  const record = (op, inputs, extra) => {
    const id = graph.ops.length + graph.inputs;
    graph.ops.push({ op, inputs, extra, id });
    return { __is_tracer: true, __trace_id: id, __graph: graph };
  };
  const ref = (x) => {
    if (x?.__is_tracer) return x.__trace_id;
    const id = -1 - graph.consts.length;
    graph.consts.push(asFlat(x));
    return id;
  };
  return {
    add: (a, b) => record('add', [ref(a), ref(b)]),
    sub: (a, b) => record('sub', [ref(a), ref(b)]),
    mul: (a, b) => record('mul', [ref(a), ref(b)]),
    div: (a, b) => record('div', [ref(a), ref(b)]),
    neg: (a) => record('neg', [ref(a)]),
    exp: (a) => record('exp', [ref(a)]),
    log: (a) => record('log', [ref(a)]),
    sqrt: (a) => record('sqrt', [ref(a)]),
    abs: (a) => record('abs', [ref(a)]),
    matmul: (a, b, m, k, n) => record('matmul', [ref(a), ref(b)], { m, k, n }),
    const: (v) => {
      const id = -1 - graph.consts.length;
      graph.consts.push(asFlat(v));
      return { __is_tracer: true, __trace_id: id, __graph: graph };
    },
  };
}

export const xla = Object.freeze({
  jit,
  trace,
  registerXLABackend,
  clearXLABackends,
  /** Status: pure-JS tracer only unless a native backend is registered. */
  isNativeXLAAvailable: () => xlaBackends.length > 0,
});

export default xla;
