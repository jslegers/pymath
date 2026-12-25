/**
 * Lightweight symbolic expressions for exact-vs-floating verification.
 * Not a full SymPy CAS — supports rationals, symbols, +, -, *, /, ** and
 * numerical eval / exact equality checks against floating results.
 */

function gcd(a, b) {
  a = Math.abs(a); b = Math.abs(b);
  while (b) { const t = b; b = a % b; a = t; }
  return a || 1;
}

export class Rational {
  constructor(n, d = 1) {
    if (d === 0) throw new RangeError('division by zero');
    if (d < 0) { n = -n; d = -d; }
    const g = gcd(n, d);
    this.n = n / g;
    this.d = d / g;
  }
  static from(x) {
    if (x instanceof Rational) return x;
    if (Number.isInteger(x)) return new Rational(x, 1);
    // approximate float as rational via continued fraction (bounded)
    return floatToRational(Number(x));
  }
  add(o) {
    const r = Rational.from(o);
    return new Rational(this.n * r.d + r.n * this.d, this.d * r.d);
  }
  sub(o) {
    const r = Rational.from(o);
    return new Rational(this.n * r.d - r.n * this.d, this.d * r.d);
  }
  mul(o) {
    const r = Rational.from(o);
    return new Rational(this.n * r.n, this.d * r.d);
  }
  div(o) {
    const r = Rational.from(o);
    return new Rational(this.n * r.d, this.d * r.n);
  }
  pow(k) {
    if (!Number.isInteger(k)) throw new TypeError('integer powers only');
    if (k === 0) return new Rational(1, 1);
    if (k > 0) return new Rational(this.n ** k, this.d ** k);
    return new Rational(this.d ** -k, this.n ** -k);
  }
  neg() {
    return new Rational(-this.n, this.d);
  }
  evalf() {
    return this.n / this.d;
  }
  equals(o) {
    const r = Rational.from(o);
    return this.n === r.n && this.d === r.d;
  }
  toString() {
    return this.d === 1 ? String(this.n) : `${this.n}/${this.d}`;
  }
}

function floatToRational(x, maxDen = 1e6) {
  if (!Number.isFinite(x)) throw new RangeError('non-finite');
  const sign = x < 0 ? -1 : 1;
  x = Math.abs(x);
  let a0 = Math.floor(x);
  if (Math.abs(x - a0) < 1e-12) return new Rational(sign * a0, 1);
  let p0 = 1, q0 = 0, p1 = a0, q1 = 1;
  let frac = x - a0;
  for (let i = 0; i < 20; i++) {
    if (frac < 1e-15) break;
    frac = 1 / frac;
    const ai = Math.floor(frac);
    const p = ai * p1 + p0;
    const q = ai * q1 + q0;
    if (q > maxDen) break;
    p0 = p1; q0 = q1; p1 = p; q1 = q;
    frac = frac - ai;
    if (Math.abs(x - p1 / q1) < 1e-12) break;
  }
  return new Rational(sign * p1, q1);
}

export class Symbol {
  constructor(name) {
    this.name = name;
  }
  toString() {
    return this.name;
  }
}

export class Expr {
  constructor(op, args) {
    this.op = op; // 'add'|'mul'|'pow'|'neg'|'sym'|'rat'|'num'
    this.args = args;
  }

  static sym(name) {
    return new Expr('sym', [new Symbol(name)]);
  }
  static num(n) {
    if (typeof n === 'number' && !Number.isInteger(n)) {
      return new Expr('rat', [Rational.from(n)]);
    }
    return new Expr('rat', [Rational.from(n)]);
  }

  add(o) {
    return new Expr('add', [this, asExpr(o)]);
  }
  sub(o) {
    return this.add(asExpr(o).neg());
  }
  mul(o) {
    return new Expr('mul', [this, asExpr(o)]);
  }
  div(o) {
    return this.mul(new Expr('pow', [asExpr(o), Expr.num(-1)]));
  }
  pow(k) {
    return new Expr('pow', [this, asExpr(k)]);
  }
  neg() {
    return new Expr('neg', [this]);
  }

  /** Substitute symbols and evaluate numerically or exactly. */
  subs(map = {}) {
    return evalExpr(this, map, true);
  }

  evalf(map = {}) {
    return evalExpr(this, map, false);
  }

  /** Expand simple products of sums (limited). */
  expand() {
    return expandExpr(this);
  }

  equals(other) {
    const a = this.expand().subs({});
    const b = asExpr(other).expand().subs({});
    if (a instanceof Rational && b instanceof Rational) return a.equals(b);
    return String(a) === String(b);
  }

  toString() {
    return exprToString(this);
  }
}

function asExpr(o) {
  if (o instanceof Expr) return o;
  if (o instanceof Symbol) return new Expr('sym', [o]);
  if (o instanceof Rational) return new Expr('rat', [o]);
  return Expr.num(o);
}

function evalExpr(e, map, exact) {
  if (!(e instanceof Expr)) return e;
  switch (e.op) {
    case 'sym': {
      const name = e.args[0].name;
      if (Object.prototype.hasOwnProperty.call(map, name)) {
        const v = map[name];
        return exact ? Rational.from(v) : Number(v);
      }
      return e;
    }
    case 'rat':
      return exact ? e.args[0] : e.args[0].evalf();
    case 'neg': {
      const v = evalExpr(e.args[0], map, exact);
      if (v instanceof Rational) return v.neg();
      if (v instanceof Expr) return v.neg();
      return -v;
    }
    case 'add': {
      const a = evalExpr(e.args[0], map, exact);
      const b = evalExpr(e.args[1], map, exact);
      if (a instanceof Rational && b instanceof Rational) return a.add(b);
      if (typeof a === 'number' && typeof b === 'number') return a + b;
      return asExpr(a).add(b);
    }
    case 'mul': {
      const a = evalExpr(e.args[0], map, exact);
      const b = evalExpr(e.args[1], map, exact);
      if (a instanceof Rational && b instanceof Rational) return a.mul(b);
      if (typeof a === 'number' && typeof b === 'number') return a * b;
      return asExpr(a).mul(b);
    }
    case 'pow': {
      const a = evalExpr(e.args[0], map, exact);
      const b = evalExpr(e.args[1], map, exact);
      if (a instanceof Rational && typeof b === 'number' && Number.isInteger(b)) return a.pow(b);
      if (a instanceof Rational && b instanceof Rational && b.d === 1) return a.pow(b.n);
      if (typeof a === 'number' && typeof b === 'number') return a ** b;
      return asExpr(a).pow(b);
    }
    default:
      return e;
  }
}

function expandExpr(e) {
  if (!(e instanceof Expr)) return e;
  if (e.op === 'mul') {
    const a = expandExpr(e.args[0]);
    const b = expandExpr(e.args[1]);
    if (a instanceof Expr && a.op === 'add') {
      return expandExpr(a.args[0].mul(b).add(a.args[1].mul(b)));
    }
    if (b instanceof Expr && b.op === 'add') {
      return expandExpr(a.mul(b.args[0]).add(a.mul(b.args[1])));
    }
  }
  if (e.op === 'add') {
    return expandExpr(e.args[0]).add(expandExpr(e.args[1]));
  }
  return e;
}

function exprToString(e) {
  if (!(e instanceof Expr)) return String(e);
  switch (e.op) {
    case 'sym': return e.args[0].name;
    case 'rat': return e.args[0].toString();
    case 'neg': return `-(${exprToString(e.args[0])})`;
    case 'add': return `(${exprToString(e.args[0])} + ${exprToString(e.args[1])})`;
    case 'mul': return `(${exprToString(e.args[0])} * ${exprToString(e.args[1])})`;
    case 'pow': return `(${exprToString(e.args[0])} ** ${exprToString(e.args[1])})`;
    default: return '?';
  }
}

export function symbols(...names) {
  if (names.length === 1 && typeof names[0] === 'string' && names[0].includes(' ')) {
    return names[0].trim().split(/\s+/).map((n) => Expr.sym(n));
  }
  return names.map((n) => Expr.sym(n));
}

export function simplify(e) {
  return asExpr(e).expand().subs({});
}

/**
 * Compare floating result to exact symbolic expression.
 * @returns {{ ok: boolean, exact: number, approx: number, absErr: number, relErr: number }}
 */
export function verifyFloat(expr, floatValue, subs = {}, { rtol = 1e-9, atol = 1e-12 } = {}) {
  const exactVal = asExpr(expr).evalf(subs);
  const absErr = Math.abs(exactVal - floatValue);
  const relErr = absErr / Math.max(Math.abs(exactVal), 1e-15);
  const ok = absErr <= atol + rtol * Math.abs(exactVal);
  return { ok, exact: exactVal, approx: floatValue, absErr, relErr };
}

export const sympy = Object.freeze({
  Rational,
  Symbol,
  Expr,
  symbols,
  simplify,
  verifyFloat,
  Integer: (n) => new Rational(n, 1),
  Float: (x) => Rational.from(x),
});

export default sympy;

// ---------------------------------------------------------------------------
// Extended CAS: diff, integrate (poly), solve (linear), Poly helpers
// ---------------------------------------------------------------------------

/** Differentiate expr w.r.t. symbol name. */
export function diff(expr, symName) {
  const e = asExpr(expr);
  return diffExpr(e, typeof symName === 'string' ? symName : symName?.args?.[0]?.name ?? String(symName));
}

function diffExpr(e, sym) {
  if (!(e instanceof Expr)) return Expr.num(0);
  switch (e.op) {
    case 'sym':
      return Expr.num(e.args[0].name === sym ? 1 : 0);
    case 'rat':
      return Expr.num(0);
    case 'neg':
      return diffExpr(e.args[0], sym).neg();
    case 'add':
      return diffExpr(e.args[0], sym).add(diffExpr(e.args[1], sym));
    case 'mul': {
      // product rule
      const a = e.args[0], b = e.args[1];
      return diffExpr(a, sym).mul(b).add(a.mul(diffExpr(b, sym)));
    }
    case 'pow': {
      const base = e.args[0];
      const exp = e.args[1];
      // d/dx base^n = n * base^(n-1) * base' when n constant integer
      const expVal = evalExpr(exp, {}, true);
      if (expVal instanceof Rational && expVal.d === 1) {
        const n = expVal.n;
        if (n === 0) return Expr.num(0);
        return Expr.num(n).mul(base.pow(n - 1)).mul(diffExpr(base, sym));
      }
      // limited: treat exp as constant if no sym
      if (!freeSymbols(exp).has(sym)) {
        // a^u where u const — a' * u * a^(u-1)  (numeric u)
        const u = evalExpr(exp, {}, false);
        return diffExpr(base, sym).mul(Expr.num(u)).mul(base.pow(u - 1));
      }
      throw new Error('diff: non-integer / symbolic exponents not fully supported');
    }
    default:
      return Expr.num(0);
  }
}

function freeSymbols(e, set = new Set()) {
  if (!(e instanceof Expr)) return set;
  if (e.op === 'sym') set.add(e.args[0].name);
  else e.args.forEach((a) => freeSymbols(a, set));
  return set;
}

/** Integrate polynomial expressions in one symbol (definite optional). */
export function integrate(expr, symName, lo = null, hi = null) {
  const sym = typeof symName === 'string' ? symName : symName?.args?.[0]?.name ?? String(symName);
  const anti = integrateExpr(asExpr(expr), sym);
  if (lo == null || hi == null) return anti;
  const Fhi = asExpr(anti).evalf({ [sym]: hi });
  const Flo = asExpr(anti).evalf({ [sym]: lo });
  return Fhi - Flo;
}

function integrateExpr(e, sym) {
  // Convert to poly coeffs if possible
  try {
    const poly = asPoly(e, sym);
    // integrate sum c_k x^k -> c_k/(k+1) x^(k+1)
    let acc = Expr.num(0);
    for (const [k, c] of poly) {
      const ck = Expr.num(c);
      const term = ck.div(Expr.num(k + 1)).mul(Expr.sym(sym).pow(k + 1));
      acc = acc.add(term);
    }
    return acc;
  } catch {
    throw new Error('integrate: only polynomials in one symbol are supported');
  }
}

/** Represent expr as Map degree -> coefficient number for symbol. */
function asPoly(e, sym) {
  const expanded = asExpr(e).expand();
  const coeffs = new Map(); // degree -> number
  function addTerm(degree, coef) {
    coeffs.set(degree, (coeffs.get(degree) || 0) + coef);
  }
  function walk(node, coefMul = 1, degAdd = 0) {
    if (!(node instanceof Expr)) {
      addTerm(degAdd, coefMul * Number(node));
      return;
    }
    switch (node.op) {
      case 'rat':
        addTerm(degAdd, coefMul * node.args[0].evalf());
        return;
      case 'sym':
        if (node.args[0].name === sym) addTerm(degAdd + 1, coefMul);
        else throw new Error('poly: unexpected symbol ' + node.args[0].name);
        return;
      case 'neg':
        walk(node.args[0], -coefMul, degAdd);
        return;
      case 'add':
        walk(node.args[0], coefMul, degAdd);
        walk(node.args[1], coefMul, degAdd);
        return;
      case 'mul': {
        // distribute only simple cases
        const a = node.args[0], b = node.args[1];
        if (a.op === 'rat' || a.op === 'num') {
          walk(b, coefMul * evalExpr(a, {}, false), degAdd);
        } else if (b.op === 'rat') {
          walk(a, coefMul * evalExpr(b, {}, false), degAdd);
        } else if (a.op === 'sym' && a.args[0].name === sym) {
          walk(b, coefMul, degAdd + 1);
        } else if (b.op === 'sym' && b.args[0].name === sym) {
          walk(a, coefMul, degAdd + 1);
        } else if (a.op === 'pow' && a.args[0].op === 'sym' && a.args[0].args[0].name === sym) {
          const d = evalExpr(a.args[1], {}, false);
          walk(b, coefMul, degAdd + d);
        } else if (b.op === 'pow' && b.args[0].op === 'sym' && b.args[0].args[0].name === sym) {
          const d = evalExpr(b.args[1], {}, false);
          walk(a, coefMul, degAdd + d);
        } else {
          throw new Error('poly: complex product');
        }
        return;
      }
      case 'pow': {
        if (node.args[0].op === 'sym' && node.args[0].args[0].name === sym) {
          const d = evalExpr(node.args[1], {}, false);
          if (!Number.isInteger(d) || d < 0) throw new Error('poly: bad degree');
          addTerm(degAdd + d, coefMul);
          return;
        }
        throw new Error('poly: power of non-symbol');
      }
      default:
        throw new Error('poly: unsupported');
    }
  }
  walk(expanded);
  return coeffs;
}

/**
 * Solve a linear equation expr = 0 for sym, or system of linear eqs.
 * solve(expr, x) or solve([eq1, eq2], [x, y])
 */
export function solve(eqs, syms) {
  if (!Array.isArray(eqs)) {
    const sym = typeof syms === 'string' ? syms : syms?.args?.[0]?.name ?? String(syms);
    // expr = 0 linear in sym: a*x + b = 0 -> x = -b/a
    const poly = asPoly(asExpr(eqs), sym);
    const a = poly.get(1) || 0;
    const b = poly.get(0) || 0;
    if (Math.abs(a) < 1e-15) throw new Error('solve: not linear or no solution');
    for (const [d] of poly) if (d > 1) throw new Error('solve: higher degree');
    return -b / a;
  }
  // 2x2 linear system via substitution / matrix
  const vars = syms.map((s) => (typeof s === 'string' ? s : s.args?.[0]?.name ?? String(s)));
  if (vars.length !== eqs.length) throw new RangeError('system size mismatch');
  if (vars.length === 1) return [solve(eqs[0], vars[0])];
  if (vars.length === 2) {
    // a1 x + b1 y + c1 = 0, a2 x + b2 y + c2 = 0
    const coeffs = eqs.map((eq) => {
      const e = asExpr(eq).expand();
      return extractLinear2(e, vars[0], vars[1]);
    });
    const [[a1, b1, c1], [a2, b2, c2]] = coeffs;
    const det = a1 * b2 - a2 * b1;
    if (Math.abs(det) < 1e-15) throw new Error('solve: singular system');
    const x = (b1 * c2 - b2 * c1) / det;
    const y = (a2 * c1 - a1 * c2) / det;
    return [x, y];
  }
  throw new Error('solve: only 1–2 variable linear systems supported');
}

function extractLinear2(e, x, y) {
  // Return [a,b,c] for a x + b y + c via evaluation
  const f = (xv, yv) => Number(asExpr(e).evalf({ [x]: xv, [y]: yv }));
  const c = f(0, 0);
  const a = f(1, 0) - c;
  const b = f(0, 1) - c;
  return [a, b, c];
}

export function Poly(expr, symName) {
  const sym = typeof symName === 'string' ? symName : symName?.args?.[0]?.name;
  const coeffs = asPoly(asExpr(expr), sym);
  const maxDeg = Math.max(0, ...coeffs.keys());
  const list = [];
  for (let d = maxDeg; d >= 0; d--) list.push(coeffs.get(d) || 0);
  return Object.freeze({
    degree: maxDeg,
    coeffs: list, // highest degree first
    asMap: coeffs,
    eval: (x) => list.reduce((s, c) => s * x + c, 0),
  });
}

// sympy was Object.freeze'd above — re-export extended API via sympyEx
export const sympyEx = Object.freeze({
  ...sympy,
  diff,
  integrate,
  solve,
  Poly,
  freeSymbols: (e) => [...freeSymbols(asExpr(e))],
});
