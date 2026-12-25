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
