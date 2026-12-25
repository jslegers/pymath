/**
 * SciPy-inspired numerical algorithms implemented in portable JavaScript.
 * Expanded in v23: richer stats (t-tests, chi-square, ranks, distributions),
 * signal (convolve/correlate), spatial distances, better optimization &
 * integration, and performance-conscious helpers that avoid needless
 * allocations on typed-array inputs.
 *
 * These are focused, dependency-free implementations — not full SciPy parity.
 */
import { asarray, linalg as ndLinalg } from './ndarray.js';
import { linalg as npLinalg } from './advanced.js';
import * as fftMod from './fft.js';

// ---- shared numeric helpers (allocation-light where possible) ----
const toNumArr = (a) => {
  if (ArrayBuffer.isView(a) && !(a instanceof DataView)) return Array.from(a, Number);
  if (Array.isArray(a)) return a.map(Number);
  return Array.from(a, Number);
};
const finite = (a) => {
  const out = [];
  const src = ArrayBuffer.isView(a) && !(a instanceof DataView) ? a : Array.from(a);
  for (let i = 0; i < src.length; i++) {
    const v = Number(src[i]);
    if (Number.isFinite(v)) out.push(v);
  }
  return out;
};
const mean = (a) => {
  const n = a.length;
  if (!n) return NaN;
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i];
  return s / n;
};
const variance = (a, ddof = 0) => {
  const n = a.length;
  if (n <= ddof) return NaN;
  const m = mean(a);
  let s = 0;
  for (let i = 0; i < n; i++) {
    const d = a[i] - m;
    s += d * d;
  }
  return s / (n - ddof);
};
const std = (a, ddof = 0) => Math.sqrt(variance(a, ddof));
const sum = (a) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return s;
};
const dot = (a, b) => {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
};
const erf = (x) => {
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
};
const normalCDF = (x) => 0.5 * (1 + erf(x / Math.SQRT2));
const normalPDF = (x) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
/** Approximate inverse normal CDF (Acklam / Beasley-Springer style). */
const normalPPF = (p) => {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  if (p === 0.5) return 0;
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.383577459334453e2, -3.066479806614716e1, 2.506628277459239e0
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e0,
    -2.549732539343734e0, 4.374664141464968e0, 2.938163982698783e0
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996e0,
    3.754408661907416e0
  ];
  const plow = 0.02425;
  const phigh = 1 - plow;
  let q, r;
  if (p < plow) {
    q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p > phigh) {
    q = Math.sqrt(-2 * Math.log(1 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  q = p - 0.5;
  r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
};
const rankdata = (a, method = 'average') => {
  const n = a.length;
  const idx = Array.from({ length: n }, (_, i) => i);
  idx.sort((i, j) => a[i] - a[j] || i - j);
  const ranks = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let j = i + 1;
    while (j < n && a[idx[j]] === a[idx[i]]) j++;
    let r;
    if (method === 'average') r = (i + 1 + j) / 2;
    else if (method === 'min') r = i + 1;
    else if (method === 'max') r = j;
    else r = i + 1;
    for (let k = i; k < j; k++) ranks[idx[k]] = r;
    i = j;
  }
  return ranks;
};

// ---- stats ----
export const stats = Object.freeze({
  describe(data) {
    const a = finite(data).sort((x, y) => x - y);
    if (!a.length) return { n: 0, min: NaN, max: NaN, mean: NaN, variance: NaN, skewness: NaN, kurtosis: NaN };
    const m = mean(a);
    const v = variance(a);
    const sd = Math.sqrt(v);
    let m3 = 0, m4 = 0;
    for (let i = 0; i < a.length; i++) {
      const d = a[i] - m;
      const d2 = d * d;
      m3 += d2 * d;
      m4 += d2 * d2;
    }
    m3 /= a.length;
    m4 /= a.length;
    return {
      n: a.length,
      min: a[0],
      max: a[a.length - 1],
      mean: m,
      variance: v,
      skewness: sd ? m3 / (sd * sd * sd) : NaN,
      kurtosis: v ? m4 / (v * v) - 3 : NaN
    };
  },
  median_abs_deviation(data, { center = null, scale = 1 } = {}) {
    const a = finite(data);
    if (!a.length) return NaN;
    const sorted = a.slice().sort((x, y) => x - y);
    const med = center != null ? center :
      (sorted.length % 2 ? sorted[(sorted.length - 1) / 2] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2);
    const d = a.map((x) => Math.abs(x - med)).sort((x, y) => x - y);
    const mad = d.length % 2 ? d[(d.length - 1) / 2] : (d[d.length / 2 - 1] + d[d.length / 2]) / 2;
    return mad * scale;
  },
  percentileofscore(data, score, { kind = 'rank' } = {}) {
    const a = finite(data);
    if (!a.length) return NaN;
    let nle = 0, nlt = 0;
    for (let i = 0; i < a.length; i++) {
      if (a[i] < score) { nlt++; nle++; }
      else if (a[i] === score) nle++;
    }
    // SciPy: rank ≈ weak when values are unique; 'mean' averages weak/strict.
    // Default 'rank' matches historical pymath/v22 tests (weak-style).
    if (kind === 'strict') return 100 * nlt / a.length;
    if (kind === 'mean') return 100 * (nlt + nle) / 2 / a.length;
    // rank | weak
    return 100 * nle / a.length;
  },
  linregress(x, y) {
    if (x.length !== y.length || x.length < 2) throw new RangeError('linregress requires equal arrays of length >= 2');
    const a = finite(x);
    const b = finite(y);
    if (a.length !== x.length || b.length !== y.length) throw new TypeError('inputs must be finite');
    const mx = mean(a), my = mean(b);
    let ssx = 0, sxy = 0, ssy = 0;
    for (let i = 0; i < a.length; i++) {
      const dx = a[i] - mx, dy = b[i] - my;
      ssx += dx * dx;
      sxy += dx * dy;
      ssy += dy * dy;
    }
    const slope = sxy / ssx;
    const intercept = my - slope * mx;
    const r = ssx && ssy ? sxy / Math.sqrt(ssx * ssy) : NaN;
    const df = a.length - 2;
    const stderr = df > 0 && ssx ? Math.sqrt(Math.max(0, (1 - r * r) * ssy / df / ssx)) : NaN;
    let pvalue = NaN;
    if (Number.isFinite(r) && df > 0) {
      const t = r * Math.sqrt(df / Math.max(1e-15, 1 - r * r));
      pvalue = 2 * (1 - normalCDF(Math.abs(t)));
    }
    return { slope, intercept, rvalue: r, pvalue, stderr };
  },
  zscore(data, { ddof = 0 } = {}) {
    const a = finite(data);
    const m = mean(a);
    const sd = std(a, ddof);
    if (!sd) return a.map(() => NaN);
    return a.map((x) => (x - m) / sd);
  },
  pearsonr(x, y) {
    if (x.length !== y.length || x.length < 2) throw new RangeError('pearsonr requires equal arrays of length >= 2');
    const a = finite(x);
    const b = finite(y);
    if (a.length !== b.length || a.length !== x.length) throw new TypeError('inputs must be finite and pairwise complete');
    const mx = mean(a), my = mean(b);
    let num = 0, dx2 = 0, dy2 = 0;
    for (let i = 0; i < a.length; i++) {
      const dx = a[i] - mx, dy = b[i] - my;
      num += dx * dy;
      dx2 += dx * dx;
      dy2 += dy * dy;
    }
    const statistic = dx2 && dy2 ? num / Math.sqrt(dx2 * dy2) : NaN;
    const n = a.length;
    let pvalue = NaN;
    if (Number.isFinite(statistic) && n > 2) {
      const t = statistic * Math.sqrt((n - 2) / Math.max(1e-15, 1 - statistic * statistic));
      pvalue = 2 * (1 - normalCDF(Math.abs(t)));
    }
    return { statistic, pvalue };
  },
  spearmanr(x, y) {
    if (x.length !== y.length || x.length < 2) throw new RangeError('spearmanr requires equal arrays of length >= 2');
    const a = toNumArr(x), b = toNumArr(y);
    const rx = rankdata(a), ry = rankdata(b);
    return this.pearsonr(rx, ry);
  },
  kendalltau(x, y) {
    if (x.length !== y.length || x.length < 2) throw new RangeError('kendalltau requires equal arrays of length >= 2');
    const a = toNumArr(x), b = toNumArr(y);
    const n = a.length;
    let concordant = 0, discordant = 0;
    for (let i = 0; i < n - 1; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = a[i] - a[j], dy = b[i] - b[j];
        const p = dx * dy;
        if (p > 0) concordant++;
        else if (p < 0) discordant++;
      }
    }
    const total = n * (n - 1) / 2;
    const statistic = total ? (concordant - discordant) / total : NaN;
    return { statistic, pvalue: NaN };
  },
  ttest_1samp(a, popmean) {
    const x = finite(a);
    const n = x.length;
    if (n < 2) throw new RangeError('ttest_1samp needs at least 2 observations');
    const m = mean(x);
    const s = std(x, 1);
    const se = s / Math.sqrt(n);
    // zero variance: if mean matches popmean, statistic=0 and p=1; else infinite statistic
    let statistic, pvalue;
    if (!se) {
      statistic = m === popmean ? 0 : (m > popmean ? Infinity : -Infinity);
      pvalue = m === popmean ? 1 : 0;
    } else {
      statistic = (m - popmean) / se;
      pvalue = 2 * (1 - normalCDF(Math.abs(statistic)));
    }
    return { statistic, pvalue };
  },
  ttest_ind(a, b, { equal_var = true } = {}) {
    const x = finite(a), y = finite(b);
    if (x.length < 2 || y.length < 2) throw new RangeError('ttest_ind needs at least 2 observations per sample');
    const mx = mean(x), my = mean(y);
    const vx = variance(x, 1), vy = variance(y, 1);
    let se, df;
    if (equal_var) {
      const sp2 = ((x.length - 1) * vx + (y.length - 1) * vy) / (x.length + y.length - 2);
      se = Math.sqrt(sp2 * (1 / x.length + 1 / y.length));
      df = x.length + y.length - 2;
    } else {
      se = Math.sqrt(vx / x.length + vy / y.length);
      const num = (vx / x.length + vy / y.length) ** 2;
      const den = (vx / x.length) ** 2 / (x.length - 1) + (vy / y.length) ** 2 / (y.length - 1);
      df = num / den;
    }
    const statistic = se ? (mx - my) / se : NaN;
    const pvalue = Number.isFinite(statistic) ? 2 * (1 - normalCDF(Math.abs(statistic))) : NaN;
    return { statistic, pvalue, df };
  },
  ttest_rel(a, b) {
    const x = finite(a), y = finite(b);
    if (x.length !== y.length || x.length < 2) throw new RangeError('ttest_rel needs paired samples of equal length >= 2');
    const d = x.map((v, i) => v - y[i]);
    return this.ttest_1samp(d, 0);
  },
  chisquare(f_obs, f_exp = null) {
    const obs = toNumArr(f_obs);
    const exp = f_exp == null
      ? (() => { const t = sum(obs); const e = t / obs.length; return obs.map(() => e); })()
      : toNumArr(f_exp);
    if (obs.length !== exp.length) throw new RangeError('f_obs and f_exp must have same length');
    let statistic = 0;
    for (let i = 0; i < obs.length; i++) {
      if (exp[i] <= 0) throw new RangeError('expected frequencies must be positive');
      const d = obs[i] - exp[i];
      statistic += (d * d) / exp[i];
    }
    return { statistic, pvalue: NaN };
  },
  rankdata(a, { method = 'average' } = {}) {
    return Array.from(rankdata(toNumArr(a), method));
  },
  norm: Object.freeze({
    cdf: normalCDF,
    pdf: normalPDF,
    ppf: normalPPF,
    sf: (x) => 1 - normalCDF(x),
    isf: (p) => normalPPF(1 - p)
  }),
  trim_mean(a, proportiontocut = 0.1) {
    const x = finite(a).sort((u, v) => u - v);
    const n = x.length;
    if (!n) return NaN;
    const k = Math.floor(n * proportiontocut);
    if (2 * k >= n) return mean(x);
    let s = 0;
    for (let i = k; i < n - k; i++) s += x[i];
    return s / (n - 2 * k);
  },
  gmean(a) {
    const x = finite(a).filter((v) => v > 0);
    if (!x.length) return NaN;
    let s = 0;
    for (let i = 0; i < x.length; i++) s += Math.log(x[i]);
    return Math.exp(s / x.length);
  },
  hmean(a) {
    const x = finite(a).filter((v) => v > 0);
    if (!x.length) return NaN;
    let s = 0;
    for (let i = 0; i < x.length; i++) s += 1 / x[i];
    return x.length / s;
  },
  mode(a) {
    const x = finite(a);
    if (!x.length) return { mode: NaN, count: 0 };
    const freq = new Map();
    let best = x[0], bestC = 0;
    for (const v of x) {
      const c = (freq.get(v) || 0) + 1;
      freq.set(v, c);
      if (c > bestC) { bestC = c; best = v; }
    }
    return { mode: best, count: bestC };
  },
  /**
   * 1-D Wasserstein distance (earth mover's) between two empirical samples.
   */
  /** Energy distance between two 1-D samples (Székely). */
  /** Standard error of the mean. */
  sem(a, { ddof = 1 } = {}) {
    const x = finite(a);
    if (x.length <= ddof) return NaN;
    return std(x, ddof) / Math.sqrt(x.length);
  },
  variation(a, { ddof = 1 } = {}) {
    const x = finite(a);
    const m = mean(x);
    return m ? std(x, ddof) / m : NaN;
  },
    energy_distance(u, v) {
    const a = toNumArr(u), b = toNumArr(v);
    const n = a.length, m = b.length;
    if (!n || !m) throw new RangeError('energy_distance needs nonempty samples');
    let aab = 0, abb = 0, aaa = 0, bbb = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) aab += Math.abs(a[i] - b[j]);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) aaa += Math.abs(a[i] - a[j]);
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) bbb += Math.abs(b[i] - b[j]);
    return 2 * aab / (n * m) - aaa / (n * n) - bbb / (m * m);
  },
  /** Circular mean of angles in radians (or degrees if high=360). */
  circmean(samples, { high = 2 * Math.PI, low = 0 } = {}) {
    const a = toNumArr(samples);
    if (!a.length) return NaN;
    const span = high - low;
    let s = 0, c = 0;
    for (const x of a) {
      const ang = ((x - low) / span) * 2 * Math.PI;
      s += Math.sin(ang); c += Math.cos(ang);
    }
    s /= a.length; c /= a.length;
    let mean = Math.atan2(s, c);
    if (mean < 0) mean += 2 * Math.PI;
    return low + (mean / (2 * Math.PI)) * span;
  },
  /** Lightweight Gaussian KDE evaluator (1-D, Scott bandwidth). */
  gaussian_kde(dataset) {
    const data = finite(dataset);
    if (data.length < 2) throw new RangeError('gaussian_kde needs >= 2 points');
    const n = data.length;
    const m = mean(data);
    const sd = std(data, 1) || 1e-6;
    const bw = sd * Math.pow(n, -0.2); // Scott
    const inv = 1 / (bw * Math.sqrt(2 * Math.PI));
    const evaluate = (x) => {
      const xs = typeof x === 'number' ? [x] : toNumArr(x);
      return xs.map((z) => {
        let s = 0;
        for (let i = 0; i < n; i++) {
          const u = (z - data[i]) / bw;
          s += Math.exp(-0.5 * u * u);
        }
        return (s / n) * inv * bw; // *bw cancels: inv already has 1/bw
      });
    };
    // fix density factor: (1/n) * sum phi((x-xi)/bw) / bw
    const pdf = (x) => {
      const xs = typeof x === 'number' ? [x] : toNumArr(x);
      const out = xs.map((z) => {
        let s = 0;
        for (let i = 0; i < n; i++) {
          const u = (z - data[i]) / bw;
          s += Math.exp(-0.5 * u * u);
        }
        return s / (n * bw * Math.sqrt(2 * Math.PI));
      });
      return typeof x === 'number' ? out[0] : out;
    };
    return { dataset: data, factor: bw, evaluate: pdf, pdf };
  },
    wasserstein_distance(u_values, v_values, u_weights = null, v_weights = null) {
    const u = toNumArr(u_values), v = toNumArr(v_values);
    if (!u.length || !v.length) throw new RangeError('wasserstein_distance needs nonempty samples');
    const uw = u_weights ? toNumArr(u_weights) : u.map(() => 1);
    const vw = v_weights ? toNumArr(v_weights) : v.map(() => 1);
    const us = u.map((x, i) => [x, uw[i]]).sort((a, b) => a[0] - b[0]);
    const vs = v.map((x, i) => [x, vw[i]]).sort((a, b) => a[0] - b[0]);
    const uSum = us.reduce((s, p) => s + p[1], 0);
    const vSum = vs.reduce((s, p) => s + p[1], 0);
    // quantile CDFs on combined support via inverse transform integration
    let i = 0, j = 0, cu = 0, cv = 0, dist = 0, prev = null;
    const all = [...new Set([...us.map(p => p[0]), ...vs.map(p => p[0])])].sort((a, b) => a - b);
    // Use sorted samples and walk CDFs
    const uvals = us.map(p => p[0]), uwt = us.map(p => p[1] / uSum);
    const vvals = vs.map(p => p[0]), vwt = vs.map(p => p[1] / vSum);
    // Compute via sorted union of quantiles (discrete)
    let iu = 0, iv = 0;
    cu = 0; cv = 0;
    // Simplified: 1-Wasserstein between empirical measures = integral |U^{-1}-V^{-1}|
    // Approximate with weighted sorted values
    const makeCdf = (vals, wts) => {
      const pts = [];
      let c = 0;
      for (let k = 0; k < vals.length; k++) {
        c += wts[k];
        pts.push({ x: vals[k], c });
      }
      return pts;
    };
    const U = makeCdf(uvals, uwt);
    const V = makeCdf(vvals, vwt);
    // integrate |quantile_u - quantile_v| over p in (0,1)
    const quant = (pts, p) => {
      for (let k = 0; k < pts.length; k++) if (pts[k].c >= p) return pts[k].x;
      return pts[pts.length - 1].x;
    };
    const steps = 256;
    for (let s = 0; s < steps; s++) {
      const p = (s + 0.5) / steps;
      dist += Math.abs(quant(U, p) - quant(V, p));
    }
    return dist / steps;
  },
    /** Shannon entropy of probability vector (base e by default). */
  entropy(pk, qk = null, { base = Math.E } = {}) {
    const p = toNumArr(pk).map(Number);
    const s = p.reduce((a, b) => a + b, 0);
    if (s <= 0) return 0;
    const pn = p.map((x) => x / s);
    if (qk == null) {
      let h = 0;
      for (const x of pn) if (x > 0) h -= x * Math.log(x);
      return h / Math.log(base);
    }
    const q = toNumArr(qk).map(Number);
    const qs = q.reduce((a, b) => a + b, 0);
    const qn = q.map((x) => x / qs);
    let h = 0;
    for (let i = 0; i < pn.length; i++) if (pn[i] > 0 && qn[i] > 0) h += pn[i] * Math.log(pn[i] / qn[i]);
    return h / Math.log(base);
  },
    iqr(a) {
    const x = finite(a).sort((u, v) => u - v);
    if (x.length < 2) return NaN;
    const q = (p) => {
      const pos = (x.length - 1) * p;
      const lo = Math.floor(pos), hi = Math.ceil(pos);
      if (lo === hi) return x[lo];
      return x[lo] * (hi - pos) + x[hi] * (pos - lo);
    };
    return q(0.75) - q(0.25);
  },
  /**
   * Two-sample Kolmogorov–Smirnov statistic (asymptotic p-value approx).
   */
  ks_2samp(data1, data2) {
    const a = finite(data1).sort((x, y) => x - y);
    const b = finite(data2).sort((x, y) => x - y);
    if (!a.length || !b.length) throw new RangeError('ks_2samp needs nonempty samples');
    const n1 = a.length, n2 = b.length;
    // Merge sorted values and track both ECDFs
    const vals = [];
    {
      let i = 0, j = 0;
      while (i < n1 || j < n2) {
        if (j >= n2 || (i < n1 && a[i] <= b[j])) vals.push(a[i++]);
        else vals.push(b[j++]);
      }
    }
    let i = 0, j = 0, d = 0;
    for (const v of vals) {
      while (i < n1 && a[i] <= v) i++;
      while (j < n2 && b[j] <= v) j++;
      d = Math.max(d, Math.abs(i / n1 - j / n2));
    }
    // asymptotic p-value (Stephens)
    const en = Math.sqrt((n1 * n2) / (n1 + n2));
    const lam = (en + 0.12 + 0.11 / en) * d;
    let p = 0;
    for (let k = 1; k < 100; k++) {
      const term = Math.exp(-2 * lam * lam * k * k);
      p += (k % 2 ? 1 : -1) * term;
      if (term < 1e-12) break;
    }
    p = Math.max(0, Math.min(1, 2 * p));
    return { statistic: d, pvalue: p };
  },
  /**
   * Mann–Whitney U (two-sided, asymptotic normal p-value).
   */
  mannwhitneyu(x, y, { alternative = 'two-sided' } = {}) {
    const a = finite(x), b = finite(y);
    const n1 = a.length, n2 = b.length;
    if (!n1 || !n2) throw new RangeError('mannwhitneyu needs nonempty samples');
    const combined = a.map((v) => ({ v, g: 0 })).concat(b.map((v) => ({ v, g: 1 })));
    combined.sort((p, q) => p.v - q.v || p.g - q.g);
    const ranks = new Float64Array(combined.length);
    let i = 0;
    while (i < combined.length) {
      let j = i + 1;
      while (j < combined.length && combined[j].v === combined[i].v) j++;
      const avg = (i + 1 + j) / 2;
      for (let k = i; k < j; k++) ranks[k] = avg;
      i = j;
    }
    let R1 = 0;
    for (let k = 0; k < combined.length; k++) if (combined[k].g === 0) R1 += ranks[k];
    const U1 = R1 - (n1 * (n1 + 1)) / 2;
    const U = Math.min(U1, n1 * n2 - U1);
    const mu = n1 * n2 / 2;
    const sigma = Math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12);
    const z = sigma ? (U - mu) / sigma : 0;
    let pvalue = 2 * (1 - normalCDF(Math.abs(z)));
    if (alternative === 'less') pvalue = normalCDF(z);
    else if (alternative === 'greater') pvalue = 1 - normalCDF(z);
    return { statistic: U1, pvalue };
  },
    /**
   * Percentile bootstrap for a scalar statistic.
   * @param {number[]} data
   * @param {(sample:number[])=>number} statistic
   * @param {{n_resamples?:number, random_state?:number, confidence_level?:number}} [opts]
   */
  bootstrap(data, statistic, { n_resamples = 999, random_state = 42, confidence_level = 0.95 } = {}) {
    const a = finite(data);
    const n = a.length;
    if (!n) throw new RangeError('bootstrap requires nonempty data');
    // simple LCG
    let seed = (random_state >>> 0) || 1;
    const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 0x100000000; };
    const samples = new Float64Array(n_resamples);
    const buf = new Float64Array(n);
    for (let b = 0; b < n_resamples; b++) {
      for (let i = 0; i < n; i++) buf[i] = a[(rand() * n) | 0];
      samples[b] = statistic(Array.from(buf));
    }
    samples.sort();
    const alpha = (1 - confidence_level) / 2;
    const lo = samples[Math.max(0, Math.floor(alpha * n_resamples))];
    const hi = samples[Math.min(n_resamples - 1, Math.floor((1 - alpha) * n_resamples))];
    const observed = statistic(a);
    return { confidence_interval: [lo, hi], standard_error: std(Array.from(samples)), observed };
  },
  /** Exponential weighted moving average (adjust=true style). */
  ewma(data, { alpha = 0.3, adjust = true } = {}) {
    const a = toNumArr(data);
    if (!a.length) return [];
    const out = new Float64Array(a.length);
    if (adjust) {
      let num = 0, den = 0, w = 1;
      for (let i = 0; i < a.length; i++) {
        num = a[i] + (1 - alpha) * num;
        den = 1 + (1 - alpha) * den;
        out[i] = num / den;
      }
    } else {
      out[0] = a[0];
      for (let i = 1; i < a.length; i++) out[i] = alpha * a[i] + (1 - alpha) * out[i - 1];
    }
    return Array.from(out);
  },

  /** Central moment of order n. */
  
  wilcoxon(x, y = null, { alternative = "two-sided" } = {}) {
    let d;
    if (y == null) d = finite(x);
    else {
      const a = toNumArr(x), b = toNumArr(y);
      d = a.map((v, i) => v - b[i]).filter((v) => v !== 0 && Number.isFinite(v));
    }
    if (!d.length) return { statistic: 0, pvalue: 1 };
    const abs = d.map((v) => Math.abs(v));
    const order = abs.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
    const ranks = Array(d.length);
    for (let i = 0; i < order.length; ) {
      let j = i;
      while (j < order.length && order[j][0] === order[i][0]) j++;
      const avg = (i + j + 1) / 2; // 1-based avg rank
      for (let k = i; k < j; k++) ranks[order[k][1]] = avg;
      i = j;
    }
    let wPos = 0, wNeg = 0;
    for (let i = 0; i < d.length; i++) {
      if (d[i] > 0) wPos += ranks[i];
      else wNeg += ranks[i];
    }
    const W = Math.min(wPos, wNeg);
    const n = d.length;
    const mean = n * (n + 1) / 4;
    const se = Math.sqrt(n * (n + 1) * (2 * n + 1) / 24);
    const z = se ? (W - mean) / se : 0;
    let p = 2 * (1 - normalCDF(Math.abs(z)));
    if (alternative === "greater") p = 1 - normalCDF(z);
    if (alternative === "less") p = normalCDF(z);
    return { statistic: W, pvalue: Math.min(1, Math.max(0, p)) };
  },
  kruskal(...samples) {
    const groups = samples.map(finite);
    const all = [];
    groups.forEach((g, gi) => g.forEach((v) => all.push({ v, gi })));
    all.sort((a, b) => a.v - b.v);
    const ranks = Array(all.length);
    for (let i = 0; i < all.length; ) {
      let j = i;
      while (j < all.length && all[j].v === all[i].v) j++;
      const avg = (i + j + 1) / 2;
      for (let k = i; k < j; k++) ranks[k] = avg;
      i = j;
    }
    const rankSum = groups.map(() => 0);
    const counts = groups.map((g) => g.length);
    all.forEach((item, i) => { rankSum[item.gi] += ranks[i]; });
    const N = all.length;
    let H = 0;
    for (let i = 0; i < groups.length; i++) {
      H += rankSum[i] * rankSum[i] / counts[i];
    }
    H = (12 / (N * (N + 1))) * H - 3 * (N + 1);
    const df = groups.length - 1;
    const z = df ? ((H / df) ** (1 / 3) - (1 - 2 / (9 * df))) / Math.sqrt(2 / (9 * df)) : 0;
    const p = 1 - normalCDF(z);
    return { statistic: H, pvalue: Math.min(1, Math.max(0, p)) };
  },
  theilslopes(y, x = null) {
    const yy = toNumArr(y);
    const xx = x == null ? yy.map((_, i) => i) : toNumArr(x);
    const slopes = [];
    for (let i = 0; i < xx.length; i++)
      for (let j = i + 1; j < xx.length; j++)
        if (xx[j] !== xx[i]) slopes.push((yy[j] - yy[i]) / (xx[j] - xx[i]));
    slopes.sort((a, b) => a - b);
    const mid = slopes.length >> 1;
    const slope = slopes.length % 2 ? slopes[mid] : 0.5 * (slopes[mid - 1] + slopes[mid]);
    const intercepts = yy.map((yi, i) => yi - slope * xx[i]).sort((a, b) => a - b);
    const im = intercepts.length >> 1;
    const intercept = intercepts.length % 2 ? intercepts[im] : 0.5 * (intercepts[im - 1] + intercepts[im]);
    return { slope, intercept, low_slope: slopes[Math.floor(slopes.length * 0.025)] ?? slope, high_slope: slopes[Math.floor(slopes.length * 0.975)] ?? slope };
  },
  moment(a, moment = 1) {
    const x = finite(a);
    if (!x.length) return NaN;
    if (moment === 1) return 0; // central
    const m = mean(x);
    let s = 0;
    for (let i = 0; i < x.length; i++) s += (x[i] - m) ** moment;
    return s / x.length;
  },
  skew(a, { bias = true } = {}) {
    const x = finite(a);
    const n = x.length;
    if (n < 3) return NaN;
    const m = mean(x);
    const m2 = variance(x, 0);
    const m3 = this.moment(x, 3);
    const g1 = m2 ? m3 / m2 ** 1.5 : NaN;
    if (bias) return g1;
    return Math.sqrt(n * (n - 1)) / (n - 2) * g1;
  },
  kurtosis(a, { fisher = true, bias = true } = {}) {
    const x = finite(a);
    const n = x.length;
    if (n < 4) return NaN;
    const m2 = variance(x, 0);
    const m4 = this.moment(x, 4);
    let g2 = m2 ? m4 / (m2 * m2) : NaN;
    if (fisher) g2 -= 3;
    return g2;
  },
  /** One-way ANOVA. Returns { statistic, pvalue } with approx F-test. */
  f_oneway(...samples) {
    const groups = samples.map(finite).filter((g) => g.length);
    if (groups.length < 2) throw new RangeError("f_oneway needs >= 2 groups");
    const k = groups.length;
    const ns = groups.map((g) => g.length);
    const N = ns.reduce((a, b) => a + b, 0);
    const means = groups.map(mean);
    const grand = sum(groups.map((g, i) => means[i] * ns[i])) / N;
    let ssb = 0, ssw = 0;
    for (let i = 0; i < k; i++) {
      ssb += ns[i] * (means[i] - grand) ** 2;
      for (const v of groups[i]) ssw += (v - means[i]) ** 2;
    }
    const dfb = k - 1, dfw = N - k;
    const msb = ssb / dfb, msw = ssw / dfw;
    const F = msw ? msb / msw : Infinity;
    // rough p-value via regularized incomplete beta / F survival approx
    const x = dfw / (dfw + dfb * F);
    // use incomplete beta approximation via continued product for small cases
    let p = 1;
    if (Number.isFinite(F) && F > 0) {
      // Wilson-Hilferty-ish transform of F to normal then survival
      const h = 2 / (9 * dfw);
      const num = F ** (1 / 3) * (1 - 2 / (9 * dfb)) - (1 - h);
      const den = Math.sqrt(h * F ** (2 / 3) + 2 / (9 * dfb));
      const z = den ? num / den : 0;
      p = 1 - normalCDF(z);
      p = Math.min(1, Math.max(0, p));
    }
    return { statistic: F, pvalue: p };
  },
  jarque_bera(a) {
    const x = finite(a);
    const n = x.length;
    if (n < 2) return { statistic: NaN, pvalue: NaN };
    const s = this.skew(x);
    const k = this.kurtosis(x, { fisher: true }); // excess
    const jb = (n / 6) * (s * s + (k * k) / 4);
    // chi2 df=2 survival: exp(-x/2)
    const p = Math.exp(-jb / 2);
    return { statistic: jb, pvalue: Math.min(1, p) };
  },
  normaltest(a) {
    return this.jarque_bera(a);
  },
  /** Shapiro-Wilk is heavy; provide D'Agostino-like alias via normaltest. */
  shapiro(a) {
    // Not a true Shapiro-Wilk — document as approximate via JB
    const jb = this.jarque_bera(a);
    return { statistic: jb.statistic, pvalue: jb.pvalue, method: "jarque_bera_approx" };
  },
  /** Pearson chi-square test of independence for 2-D contingency table. */
  chi2_contingency(observed) {
    const table = observed.map((r) => toNumArr(r));
    const R = table.length, C = table[0].length;
    const rowSum = table.map((r) => sum(r));
    const colSum = Array.from({ length: C }, (_, j) => sum(table.map((r) => r[j])));
    const total = sum(rowSum);
    let chi2 = 0;
    for (let i = 0; i < R; i++) {
      for (let j = 0; j < C; j++) {
        const e = rowSum[i] * colSum[j] / total;
        if (e > 0) chi2 += (table[i][j] - e) ** 2 / e;
      }
    }
    const df = (R - 1) * (C - 1);
    // Wilson-Hilferty chi2 survival approx
    const z = df ? ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / Math.sqrt(2 / (9 * df)) : 0;
    const p = 1 - normalCDF(z);
    return { statistic: chi2, pvalue: Math.min(1, Math.max(0, p)), dof: df };
  },
  /** Friedman test for repeated measures (ranks). */
  friedmanchisquare(...samples) {
    const groups = samples.map(toNumArr);
    const k = groups.length;
    const n = groups[0].length;
    if (groups.some((g) => g.length !== n)) throw new RangeError("friedman: equal lengths required");
    // rank within each block (row)
    let rankSum = Array(k).fill(0);
    for (let i = 0; i < n; i++) {
      const row = groups.map((g, j) => ({ v: g[i], j }));
      row.sort((a, b) => a.v - b.v);
      for (let r = 0; r < k; r++) rankSum[row[r].j] += r + 1;
    }
    const meanRank = rankSum.map((s) => s / n);
    const grand = (k + 1) / 2;
    let ssb = 0;
    for (const m of meanRank) ssb += (m - grand) ** 2;
    const chi2 = (12 * n / (k * (k + 1))) * n * ssb; // simplified
    const stat = (12 / (n * k * (k + 1))) * sum(rankSum.map((s) => s * s)) - 3 * n * (k + 1);
    const df = k - 1;
    const z = df ? ((stat / df) ** (1 / 3) - (1 - 2 / (9 * df))) / Math.sqrt(2 / (9 * df)) : 0;
    const p = 1 - normalCDF(z);
    return { statistic: stat, pvalue: Math.min(1, Math.max(0, p)) };
  },

});

// ---- linalg ----
export const linalg = Object.freeze({
  norm(a, ord = null) {
    const arr = asarray(a);
    const flat = arr.data ?? toNumArr(a);
    const vals = Array.from(flat);
    if (ord == null || ord === 2) {
      let s = 0;
      for (let i = 0; i < vals.length; i++) s += vals[i] * vals[i];
      return Math.sqrt(s);
    }
    if (ord === 1) return vals.reduce((s, v) => s + Math.abs(v), 0);
    if (ord === Infinity) return Math.max(...vals.map(Math.abs));
    if (ord === -Infinity) return Math.min(...vals.map(Math.abs));
    if (typeof npLinalg?.norm === 'function') return npLinalg.norm(a, ord);
    return NaN;
  },
  lstsq(a, b) {
    if (typeof npLinalg?.lstsq === 'function') return npLinalg.lstsq(a, b);
    throw new Error('lstsq requires advanced linalg backend');
  },
  inv(a) {
    if (typeof npLinalg?.inv === 'function') return npLinalg.inv(a);
    throw new Error('inv requires advanced linalg backend');
  },
  det(a) {
    if (typeof npLinalg?.det === 'function') return npLinalg.det(a);
    throw new Error('det requires advanced linalg backend');
  },
  solve(a, b) {
    if (typeof npLinalg?.solve === 'function') return npLinalg.solve(a, b);
    throw new Error('solve requires advanced linalg backend');
  },
  eigvals(a) {
    if (typeof npLinalg?.eigvals === 'function') return npLinalg.eigvals(a);
    throw new Error('eigvals requires advanced linalg backend');
  },

  svd(a, full_matrices = false) {
    if (ndLinalg?.svd) return ndLinalg.svd(a, full_matrices);
    throw new Error("svd requires ndarray linalg backend");
  },
  null_space(a, rcond = null) {
    if (ndLinalg?.null_space) return ndLinalg.null_space(a, rcond);
    throw new Error("null_space requires ndarray linalg backend");
  },
  pinv(a, rcond = 1e-15) {
    const A = Array.isArray(a[0]) ? a.map(toNumArr) : (() => { throw new TypeError("pinv expects 2-D"); })();
    const m = A.length, n = A[0].length;
    // Build square Gram matrix G and right-hand side structure
    const invSquare = (M) => {
      const n = M.length;
      const a = M.map((r) => r.slice());
      const id = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
      for (let i = 0; i < n; i++) {
        let piv = i;
        for (let r = i + 1; r < n; r++) if (Math.abs(a[r][i]) > Math.abs(a[piv][i])) piv = r;
        if (Math.abs(a[piv][i]) < 1e-15) throw new RangeError("singular in pinv");
        if (piv !== i) { [a[i], a[piv]] = [a[piv], a[i]]; [id[i], id[piv]] = [id[piv], id[i]]; }
        const div = a[i][i];
        for (let c = 0; c < n; c++) { a[i][c] /= div; id[i][c] /= div; }
        for (let r = 0; r < n; r++) {
          if (r === i) continue;
          const f = a[r][i];
          for (let c = 0; c < n; c++) { a[r][c] -= f * a[i][c]; id[r][c] -= f * id[i][c]; }
        }
      }
      return id;
    };
    if (m >= n) {
      const AtA = Array.from({ length: n }, () => Array(n).fill(0));
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        let s = 0; for (let k = 0; k < m; k++) s += A[k][i] * A[k][j];
        AtA[i][j] = s;
      }
      const invAtA = invSquare(AtA);
      const out = Array.from({ length: n }, () => Array(m).fill(0));
      for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
        let s = 0; for (let k = 0; k < n; k++) s += invAtA[i][k] * A[j][k];
        out[i][j] = s;
      }
      return out;
    }
    const AAt = Array.from({ length: m }, () => Array(m).fill(0));
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
      let s = 0; for (let k = 0; k < n; k++) s += A[i][k] * A[j][k];
      AAt[i][j] = s;
    }
    const invAAt = invSquare(AAt);
    const out = Array.from({ length: n }, () => Array(m).fill(0));
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
      let s = 0; for (let k = 0; k < m; k++) s += A[k][i] * invAAt[k][j];
      out[i][j] = s;
    }
    return out;
  },
  matrix_rank(a, tol = null) {
    // Rank via QR-ish diagonal dominance of R from Gram-Schmidt
    const A = Array.isArray(a[0]) ? a.map((r) => toNumArr(r).slice()) : (() => { throw new TypeError("matrix_rank expects 2-D"); })();
    const m = A.length, n = A[0].length;
    const cols = Array.from({ length: n }, (_, j) => A.map((r) => r[j]));
    let rank = 0;
    const Rdiag = [];
    for (let j = 0; j < n; j++) {
      let v = cols[j].slice();
      for (let i = 0; i < rank; i++) {
        const u = cols[i];
        const denom = dot(u, u) || 1;
        const coeff = dot(v, u) / denom;
        for (let t = 0; t < v.length; t++) v[t] -= coeff * u[t];
      }
      const nrm = Math.sqrt(dot(v, v));
      const eps = tol == null ? 1e-12 * Math.max(m, n) : tol;
      if (nrm > eps) {
        cols[rank] = v.map((x) => x / nrm);
        rank++;
      }
    }
    return rank;
  },
  cholesky(a) {
    const A = Array.isArray(a[0]) ? a.map(toNumArr) : (() => { throw new TypeError("cholesky expects 2-D"); })();
    const n = A.length;
    const L = Array.from({ length: n }, () => Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let s = 0;
        for (let k = 0; k < j; k++) s += L[i][k] * L[j][k];
        if (i === j) {
          const d = A[i][i] - s;
          if (d <= 0) throw new RangeError("matrix not positive definite");
          L[i][j] = Math.sqrt(d);
        } else {
          L[i][j] = (A[i][j] - s) / L[j][j];
        }
      }
    }
    return L;
  },
});

// ---- integrate ----
export const integrate = Object.freeze({
  trapezoid(y, x = null, dx = 1) {
    const yy = toNumArr(y);
    if (yy.length < 2) return 0;
    if (x != null) {
      const xx = toNumArr(x);
      if (xx.length !== yy.length) throw new RangeError('x and y must have same length');
      let s = 0;
      for (let i = 1; i < yy.length; i++) s += (yy[i] + yy[i - 1]) * (xx[i] - xx[i - 1]) * 0.5;
      return s;
    }
    let s = 0;
    for (let i = 1; i < yy.length; i++) s += (yy[i] + yy[i - 1]) * 0.5;
    return s * dx;
  },
  cumulative_trapezoid(y, x = null, dx = 1, { initial = null } = {}) {
    const yy = toNumArr(y);
    const out = [];
    if (initial != null) out.push(initial);
    let acc = 0;
    if (x != null) {
      const xx = toNumArr(x);
      for (let i = 1; i < yy.length; i++) {
        acc += (yy[i] + yy[i - 1]) * (xx[i] - xx[i - 1]) * 0.5;
        out.push(acc);
      }
    } else {
      for (let i = 1; i < yy.length; i++) {
        acc += (yy[i] + yy[i - 1]) * 0.5 * dx;
        out.push(acc);
      }
    }
    return out;
  },
  simpson(y, x = null, dx = 1) {
    const yy = toNumArr(y);
    const n = yy.length;
    if (n < 2) return 0;
    if (n === 2) return this.trapezoid(yy, x, dx);
    if (x != null) return this.trapezoid(yy, x);
    // Composite Simpson; if odd number of intervals, trap last segment
    const evenN = n % 2 === 0 ? n - 1 : n;
    let s = yy[0] + yy[evenN - 1];
    for (let i = 1; i < evenN - 1; i++) s += (i % 2 === 0 ? 2 : 4) * yy[i];
    let result = (dx / 3) * s;
    if (evenN < n) result += (yy[n - 1] + yy[n - 2]) * 0.5 * dx;
    return result;
  },
  quad(fn, a, b, { epsabs = 1.49e-8, limit = 50, full_output = false } = {}) {
    const simpson = (f, lo, hi) => {
      const mid = (lo + hi) / 2;
      return ((hi - lo) / 6) * (f(lo) + 4 * f(mid) + f(hi));
    };
    const adapt = (f, lo, hi, tol, whole, depth) => {
      const mid = (lo + hi) / 2;
      const left = simpson(f, lo, mid);
      const right = simpson(f, mid, hi);
      if (depth <= 0 || Math.abs(left + right - whole) <= 15 * tol) {
        return left + right + (left + right - whole) / 15;
      }
      return adapt(f, lo, mid, tol / 2, left, depth - 1) + adapt(f, mid, hi, tol / 2, right, depth - 1);
    };
    const whole = simpson(fn, a, b);
    const value = adapt(fn, a, b, epsabs, whole, limit);
    // Backward compatible: return number (v21 tests). Pass full_output:true for {value, abserr}.
    if (full_output) return { value, abserr: epsabs };
    return value;
  },

  dblquad(func, a, b, gfun, hfun, { epsabs = 1.49e-8 } = {}) {
    const outer = (x) => {
      const ya = typeof gfun === "function" ? gfun(x) : gfun;
      const yb = typeof hfun === "function" ? hfun(x) : hfun;
      return this.quad((y) => func(y, x), ya, yb);
    };
    const val = this.quad(outer, a, b);
    return [typeof val === "object" ? val.value ?? val : val, null];
  },
  fixed_quad(func, a, b, n = 5) {
    // Gauss-Legendre n=5 nodes
    const nodes = [
      [-0.9061798459, 0.2369268851],
      [-0.5384693101, 0.4786286705],
      [0, 0.5688888889],
      [0.5384693101, 0.4786286705],
      [0.9061798459, 0.2369268851],
    ];
    const mid = 0.5 * (a + b), half = 0.5 * (b - a);
    let s = 0;
    for (const [xi, wi] of nodes.slice(0, n)) {
      s += wi * func(mid + half * xi);
    }
    return [s * half, null];
  },
});

// ---- optimize ----
export const optimize = Object.freeze({
  minimize(fn, x0, { method = 'nelder-mead', tol = 1e-8, maxIter = 500, learningRate = 0.1 } = {}) {
    if (method === 'gradient' || method === 'gd') {
      let x = toNumArr(x0);
      let value = fn(x);
      for (let it = 0; it < maxIter; it++) {
        const g = x.map((v, i) => {
          const h = 1e-6 * (1 + Math.abs(v));
          const xp = x.slice(); xp[i] = v + h;
          const xm = x.slice(); xm[i] = v - h;
          return (fn(xp) - fn(xm)) / (2 * h);
        });
        const gnorm = Math.sqrt(g.reduce((s, v) => s + v * v, 0));
        if (gnorm < tol) return { x, fun: value, nit: it, success: true, message: 'gradient tolerance reached' };
        let step = learningRate, accepted = false;
        for (let j = 0; j < 24; j++) {
          const next = x.map((v, i) => v - step * g[i]);
          const nv = fn(next);
          if (nv < value) { x = next; value = nv; accepted = true; break; }
          step *= 0.5;
        }
        if (!accepted) break;
      }
      return { x, fun: value, nit: maxIter, success: false, message: 'line search stopped' };
    }
    // Nelder-Mead
    const n = Array.isArray(x0) ? x0.length : 1;
    let simplex = [];
    const xStart = toNumArr(x0);
    simplex.push(xStart.slice());
    for (let i = 0; i < n; i++) {
      const p = xStart.slice();
      p[i] = p[i] + (p[i] === 0 ? 0.00025 : 0.05 * Math.abs(p[i]));
      simplex.push(p);
    }
    const vals = simplex.map(fn);
    const alpha = 1, gamma = 2, rho = 0.5, sigma = 0.5;
    let it = 0;
    for (; it < maxIter; it++) {
      const order = vals.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]).map((p) => p[1]);
      simplex = order.map((i) => simplex[i]);
      vals.sort((a, b) => a - b);
      const centroid = new Array(n).fill(0);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) centroid[j] += simplex[i][j];
      for (let j = 0; j < n; j++) centroid[j] /= n;
      if (Math.abs(vals[n] - vals[0]) < tol) break;
      const worst = simplex[n];
      const reflected = centroid.map((c, j) => c + alpha * (c - worst[j]));
      const fr = fn(reflected);
      if (fr >= vals[0] && fr < vals[n - 1]) {
        simplex[n] = reflected; vals[n] = fr; continue;
      }
      if (fr < vals[0]) {
        const expanded = centroid.map((c, j) => c + gamma * (reflected[j] - c));
        const fe = fn(expanded);
        if (fe < fr) { simplex[n] = expanded; vals[n] = fe; }
        else { simplex[n] = reflected; vals[n] = fr; }
        continue;
      }
      const contracted = centroid.map((c, j) => c + rho * (worst[j] - c));
      const fc = fn(contracted);
      if (fc < vals[n]) { simplex[n] = contracted; vals[n] = fc; continue; }
      for (let i = 1; i <= n; i++) {
        simplex[i] = simplex[0].map((v, j) => v + sigma * (simplex[i][j] - v));
        vals[i] = fn(simplex[i]);
      }
    }
    const bestIdx = vals.indexOf(Math.min(...vals));
    return { x: simplex[bestIdx], fun: vals[bestIdx], nit: it, success: it < maxIter, message: 'nelder-mead completed' };
  },
  minimize_scalar(fn, { bracket = [-1, 1], bounds = null, method = 'bounded', xatol = 1e-8, maxIter = 500 } = {}) {
    let [a, b] = bounds ?? bracket;
    if (!(a < b)) throw new RangeError('expected lower bound < upper bound');
    const gr = (Math.sqrt(5) - 1) / 2;
    let c = b - gr * (b - a), d = a + gr * (b - a), fc = fn(c), fd = fn(d), i = 0;
    for (; i < maxIter && Math.abs(b - a) > xatol; i++) {
      if (fc < fd) { b = d; d = c; fd = fc; c = b - gr * (b - a); fc = fn(c); }
      else { a = c; c = d; fc = fd; d = a + gr * (b - a); fd = fn(d); }
    }
    const x = (a + b) / 2;
    return { x, fun: fn(x), nit: i, success: i < maxIter, message: 'bounded search completed' };
  },
  brentq(fn, a, b, { xtol = 1e-12, maxIter = 100 } = {}) {
    let fa = fn(a), fb = fn(b);
    if (fa * fb > 0) throw new RangeError('root must be bracketed');
    for (let i = 0; i < maxIter; i++) {
      const m = (a + b) / 2, fm = fn(m);
      if (Math.abs(fm) < xtol || Math.abs(b - a) < xtol) return m;
      if (fa * fm <= 0) { b = m; fb = fm; }
      else { a = m; fa = fm; }
    }
    return (a + b) / 2;
  },
  root(fn, x0, { tol = 1e-8, maxIter = 100 } = {}) {
    let x = Number(x0);
    for (let i = 0; i < maxIter; i++) {
      const y = fn(x);
      if (Math.abs(y) < tol) return { x, success: true, nit: i };
      const h = 1e-6 * (1 + Math.abs(x));
      const d = (fn(x + h) - fn(x - h)) / (2 * h);
      if (!Number.isFinite(d) || d === 0) break;
      x -= y / d;
    }
    return { x, success: false, nit: maxIter };
  },
  root_scalar(f, { bracket = null, x0 = 0, x1 = 1 } = {}) {
    if (bracket) return { root: this.brentq(f, bracket[0], bracket[1]) };
    return { root: this.brentq(f, x0, x1) };
  },
  nnls(A, b) {
    // Active-set-ish non-negative least squares via projected gradient (small)
    const rows = A.map(toNumArr);
    const m = rows.length, n = rows[0].length;
    const bb = toNumArr(b);
    let x = Array(n).fill(0);
    for (let iter = 0; iter < 200; iter++) {
      const resid = bb.map((bi, i) => {
        let s = 0; for (let j = 0; j < n; j++) s += rows[i][j] * x[j];
        return bi - s;
      });
      const grad = Array(n).fill(0);
      for (let j = 0; j < n; j++) for (let i = 0; i < m; i++) grad[j] += rows[i][j] * resid[i];
      let step = 1e-3;
      for (let j = 0; j < n; j++) x[j] = Math.max(0, x[j] + step * grad[j]);
    }
    return { x, residual: null };
  },
  curve_fit(f, xdata, ydata, p0, { maxIter = 100, tol = 1e-8 } = {}) {
    let p = toNumArr(p0);
    const x = toNumArr(xdata), y = toNumArr(ydata);
    const m = x.length, n = p.length;
    if (m !== y.length) throw new RangeError('xdata and ydata length mismatch');
    let lambda = 1e-3;
    for (let it = 0; it < maxIter; it++) {
      const residual = new Float64Array(m);
      let cost = 0;
      for (let i = 0; i < m; i++) {
        residual[i] = y[i] - f(x[i], ...p);
        cost += residual[i] * residual[i];
      }
      const J = Array.from({ length: m }, () => new Float64Array(n));
      for (let j = 0; j < n; j++) {
        const h = 1e-6 * (1 + Math.abs(p[j]));
        const pp = p.slice(); pp[j] += h;
        for (let i = 0; i < m; i++) J[i][j] = (f(x[i], ...pp) - (y[i] - residual[i])) / h;
      }
      const A = Array.from({ length: n }, () => new Float64Array(n));
      const g = new Float64Array(n);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          g[j] += J[i][j] * residual[i];
          for (let k = 0; k < n; k++) A[j][k] += J[i][j] * J[i][k];
        }
      }
      for (let j = 0; j < n; j++) A[j][j] += lambda;
      const aug = A.map((row, j) => [...row, g[j]]);
      for (let col = 0; col < n; col++) {
        let piv = col;
        for (let r = col + 1; r < n; r++) if (Math.abs(aug[r][col]) > Math.abs(aug[piv][col])) piv = r;
        [aug[col], aug[piv]] = [aug[piv], aug[col]];
        const div = aug[col][col] || 1e-15;
        for (let c = col; c <= n; c++) aug[col][c] /= div;
        for (let r = 0; r < n; r++) {
          if (r === col) continue;
          const fct = aug[r][col];
          for (let c = col; c <= n; c++) aug[r][c] -= fct * aug[col][c];
        }
      }
      const dp = aug.map((row) => row[n]);
      const pnew = p.map((v, i) => v + dp[i]);
      let costNew = 0;
      for (let i = 0; i < m; i++) {
        const r = y[i] - f(x[i], ...pnew);
        costNew += r * r;
      }
      if (costNew < cost) {
        p = pnew;
        lambda *= 0.5;
        if (Math.sqrt(dp.reduce((s, v) => s + v * v, 0)) < tol) {
          return { p, success: true, cost: costNew, nit: it };
        }
      } else {
        lambda *= 2;
      }
    }
    return { p, success: false, cost: null, nit: maxIter };
  }
});

// ---- interpolate ----
export const interpolate = Object.freeze({
  CubicSpline(x, y, { bc_type = "natural" } = {}) {
    const xx = toNumArr(x), yy = toNumArr(y);
    const n = xx.length;
    if (n < 2) throw new RangeError("CubicSpline needs >= 2 points");
    // sort by x
    const order = xx.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
    const xs = order.map((o) => o[0]);
    const ys = order.map((o) => yy[o[1]]);
    const h = [];
    for (let i = 0; i < n - 1; i++) h.push(xs[i + 1] - xs[i]);
    // natural spline second derivatives
    const A = Array.from({ length: n }, () => Array(n).fill(0));
    const rhs = Array(n).fill(0);
    A[0][0] = 1; A[n - 1][n - 1] = 1;
    for (let i = 1; i < n - 1; i++) {
      A[i][i - 1] = h[i - 1];
      A[i][i] = 2 * (h[i - 1] + h[i]);
      A[i][i + 1] = h[i];
      rhs[i] = 6 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1]);
    }
    // solve tridiagonal
    const m = rhs.slice();
    const B = A.map((r) => r.slice());
    for (let i = 1; i < n; i++) {
      const w = B[i][i - 1] / (B[i - 1][i - 1] || 1);
      B[i][i] -= w * B[i - 1][i];
      m[i] -= w * m[i - 1];
    }
    const M = Array(n).fill(0);
    M[n - 1] = m[n - 1] / (B[n - 1][n - 1] || 1);
    for (let i = n - 2; i >= 0; i--) M[i] = (m[i] - B[i][i + 1] * M[i + 1]) / (B[i][i] || 1);
    const spline = (xval) => {
      let i = 0;
      if (xval <= xs[0]) i = 0;
      else if (xval >= xs[n - 1]) i = n - 2;
      else {
        while (i < n - 2 && xs[i + 1] < xval) i++;
      }
      const hi = h[i];
      const t = xval - xs[i];
      const a = ys[i];
      const b = (ys[i + 1] - ys[i]) / hi - (2 * M[i] + M[i + 1]) * hi / 6;
      const c = M[i] / 2;
      const d = (M[i + 1] - M[i]) / (6 * hi);
      return a + b * t + c * t * t + d * t * t * t;
    };
    spline.x = xs; spline.y = ys;
    return spline;
  },
  interp1d(x, y, { kind = 'linear', fillValue = NaN, bounds_error = false } = {}) {
    if (x.length !== y.length || x.length < 2) throw new RangeError('interp1d requires equal arrays with at least two points');
    const pairs = Array.from(x, (v, i) => [Number(v), Number(y[i])]).sort((a, b) => a[0] - b[0]);
    return (q) => {
      q = Number(q);
      if (q < pairs[0][0] || q > pairs[pairs.length - 1][0]) {
        if (bounds_error) throw new RangeError('value outside interpolation range');
        return fillValue;
      }
      let i = 1;
      while (i < pairs.length && pairs[i][0] < q) i++;
      const [x0, y0] = pairs[i - 1], [x1, y1] = pairs[i];
      if (kind === 'nearest') return q - x0 <= x1 - q ? y0 : y1;
      if (kind === 'previous') return y0;
      if (kind === 'next') return y1;
      return y0 + (y1 - y0) * (q - x0) / (x1 - x0);
    };
  },
  lagrange(x, y) {
    const xx = toNumArr(x), yy = toNumArr(y);
    if (xx.length !== yy.length) throw new RangeError('x and y length mismatch');
    const n = xx.length;
    return (t) => {
      let s = 0;
      for (let i = 0; i < n; i++) {
        let term = yy[i];
        for (let j = 0; j < n; j++) {
          if (i === j) continue;
          term *= (t - xx[j]) / (xx[i] - xx[j]);
        }
        s += term;
      }
      return s;
    };
  }
});

// ---- signal ----
export const signal = Object.freeze({
  windows: Object.freeze({
    hann(M) {
      const n = M | 0;
      return Array.from({ length: n }, (_, i) => (n <= 1 ? 1 : 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1))));
    },
    hamming(M) {
      const n = M | 0;
      return Array.from({ length: n }, (_, i) => (n <= 1 ? 1 : 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (n - 1))));
    },
    blackman(M) {
      const n = M | 0;
      return Array.from({ length: n }, (_, i) => {
        if (n <= 1) return 1;
        const a = (2 * Math.PI * i) / (n - 1);
        return 0.42 - 0.5 * Math.cos(a) + 0.08 * Math.cos(2 * a);
      });
    },
    boxcar(M) { return Array.from({ length: M | 0 }, () => 1); },
    tukey(M, alpha = 0.5) {
      const n = M | 0;
      const a = Math.min(1, Math.max(0, alpha));
      return Array.from({ length: n }, (_, i) => {
        if (n === 1) return 1;
        const x = i / (n - 1);
        if (x < a / 2) return 0.5 * (1 + Math.cos(Math.PI * (2 * x / a - 1)));
        if (x > 1 - a / 2) return 0.5 * (1 + Math.cos(Math.PI * (2 * x / a - 2 / a + 1)));
        return 1;
      });
    },
  }),
  
  convolve(a, v, { mode = 'full' } = {}) {
    const x = toNumArr(a), h = toNumArr(v);
    const n = x.length, m = h.length;
    const outLen = mode === 'valid' ? Math.max(n - m + 1, 0) : mode === 'same' ? n : n + m - 1;
    const full = new Float64Array(n + m - 1);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < m; j++) full[i + j] += x[i] * h[j];
    }
    if (mode === 'full') return Array.from(full);
    if (mode === 'same') {
      const start = Math.floor((m - 1) / 2);
      return Array.from(full.subarray(start, start + n));
    }
    const start = m - 1;
    return Array.from(full.subarray(start, start + outLen));
  },
  correlate(a, v, { mode = 'full' } = {}) {
    const rev = toNumArr(v).slice().reverse();
    return this.convolve(a, rev, { mode });
  },
  detrend(data, { type = 'linear' } = {}) {
    const y = toNumArr(data);
    const n = y.length;
    if (type === 'constant') {
      const m = mean(y);
      return y.map((v) => v - m);
    }
    const x = Array.from({ length: n }, (_, i) => i);
    const { slope, intercept } = stats.linregress(x, y);
    return y.map((v, i) => v - (slope * i + intercept));
  },
  /** Uniform moving-average smooth (boxcar). */
  smooth(data, window = 5) {
    const y = toNumArr(data);
    const n = y.length;
    const w = Math.max(1, window | 0);
    const out = new Float64Array(n);
    let acc = 0;
    for (let i = 0; i < n; i++) {
      acc += y[i];
      if (i >= w) acc -= y[i - w];
      const len = i < w ? i + 1 : w;
      out[i] = acc / len;
    }
    return Array.from(out);
  },
  /** Separable 1-D Gaussian filter (sigma in samples). */
  gaussian_filter1d(data, sigma = 1, { truncate = 4 } = {}) {
    const y = toNumArr(data);
    const n = y.length;
    const radius = Math.max(1, Math.ceil(truncate * sigma));
    const kernel = new Float64Array(2 * radius + 1);
    let sumK = 0;
    for (let i = -radius; i <= radius; i++) {
      const v = Math.exp(-(i * i) / (2 * sigma * sigma));
      kernel[i + radius] = v;
      sumK += v;
    }
    for (let i = 0; i < kernel.length; i++) kernel[i] /= sumK;
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = -radius; k <= radius; k++) {
        let j = i + k;
        if (j < 0) j = -j;
        if (j >= n) j = 2 * n - 2 - j;
        if (j < 0) j = 0;
        if (j >= n) j = n - 1;
        s += y[j] * kernel[k + radius];
      }
      out[i] = s;
    }
    return Array.from(out);
  },
  /**
   * Welch periodogram PSD estimate for real signals.
   * Returns { f, Pxx }. Frequencies in cycles/sample when fs=1.
   */
  welch(x, { fs = 1, nperseg = null, noverlap = null, window = 'hann' } = {}) {
    const y = toNumArr(x);
    const n = y.length;
    let seg = nperseg == null ? Math.min(256, n) : nperseg;
    if (seg > n) seg = n;
    if (seg < 2) throw new RangeError('nperseg too small');
    let nov = noverlap == null ? Math.floor(seg / 2) : noverlap;
    if (nov >= seg) nov = seg - 1;
    const step = Math.max(1, seg - nov);
    const w = new Float64Array(seg);
    let wss = 0;
    for (let i = 0; i < seg; i++) {
      w[i] = window === 'hann' && seg > 1
        ? 0.5 * (1 - Math.cos((2 * Math.PI * i) / (seg - 1)))
        : 1;
      wss += w[i] * w[i];
    }
    const half = Math.floor(seg / 2) + 1;
    const acc = new Float64Array(half);
    let nseg = 0;
    for (let start = 0; start + seg <= n; start += step) {
      const segment = new Float64Array(seg);
      for (let i = 0; i < seg; i++) segment[i] = y[start + i] * w[i];
      for (let k = 0; k < half; k++) {
        let re = 0, im = 0;
        for (let t = 0; t < seg; t++) {
          const ang = (-2 * Math.PI * k * t) / seg;
          re += segment[t] * Math.cos(ang);
          im += segment[t] * Math.sin(ang);
        }
        const p = (re * re + im * im) / (wss * fs);
        acc[k] += (k === 0 || (seg % 2 === 0 && k === half - 1)) ? p : 2 * p;
      }
      nseg++;
    }
    if (!nseg) throw new RangeError('no segments');
    for (let k = 0; k < half; k++) acc[k] /= nseg;
    const f = Array.from({ length: half }, (_, k) => (k * fs) / seg);
    return { f, Pxx: Array.from(acc) };
  },

  hilbert(x) {
    // Analytic signal via DFT zeroing negative freqs
    const y = toNumArr(x);
    const n = y.length;
    // DFT
    const re = Array(n).fill(0), im = Array(n).fill(0);
    for (let k = 0; k < n; k++) for (let t = 0; t < n; t++) {
      const ang = -2 * Math.PI * k * t / n;
      re[k] += y[t] * Math.cos(ang);
      im[k] += y[t] * Math.sin(ang);
    }
    // double positive, zero negative
    for (let k = 0; k < n; k++) {
      if (k === 0 || (n % 2 === 0 && k === n / 2)) continue;
      if (k < n / 2) { re[k] *= 2; im[k] *= 2; }
      else { re[k] = 0; im[k] = 0; }
    }
    // inverse DFT real part is original, imag is Hilbert
    const out = Array(n);
    for (let t = 0; t < n; t++) {
      let r = 0, ii = 0;
      for (let k = 0; k < n; k++) {
        const ang = 2 * Math.PI * k * t / n;
        r += re[k] * Math.cos(ang) - im[k] * Math.sin(ang);
        ii += re[k] * Math.sin(ang) + im[k] * Math.cos(ang);
      }
      out[t] = ii / n;
    }
    return out;
  },
  find_peaks(x, { height = null, distance = 1, prominence = null } = {}) {
    const y = toNumArr(x);
    const peaks = [];
    const dist = Math.max(1, distance | 0);
    for (let i = 1; i < y.length - 1; i++) {
      if (y[i] > y[i - 1] && y[i] >= y[i + 1]) {
        if (height != null && y[i] < height) continue;
        if (peaks.length && i - peaks[peaks.length - 1] < dist) {
          if (y[i] > y[peaks[peaks.length - 1]]) peaks[peaks.length - 1] = i;
          continue;
        }
        peaks.push(i);
      }
    }
    return { peaks, properties: { peak_heights: peaks.map((i) => y[i]) } };
  },
  medfilt(x, kernel_size = 3) {
    const y = toNumArr(x);
    const k = kernel_size | 0;
    if (k < 1 || k % 2 === 0) throw new RangeError("kernel_size must be odd positive");
    const half = (k - 1) >> 1;
    const out = new Float64Array(y.length);
    for (let i = 0; i < y.length; i++) {
      const window = [];
      for (let j = i - half; j <= i + half; j++) {
        const idx = Math.min(y.length - 1, Math.max(0, j));
        window.push(y[idx]);
      }
      window.sort((a, b) => a - b);
      out[i] = window[half];
    }
    return Array.from(out);
  },
  /** Linear resampling to num samples. */
  resample(x, num) {
    const y = toNumArr(x);
    const n = y.length;
    const m = num | 0;
    if (m <= 0) return [];
    if (m === 1) return [y[0]];
    const out = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      const pos = (i * (n - 1)) / (m - 1);
      const lo = Math.floor(pos), hi = Math.min(n - 1, lo + 1);
      const t = pos - lo;
      out[i] = y[lo] * (1 - t) + y[hi] * t;
    }
    return Array.from(out);
  },
  /** Simple periodogram via |FFT|^2 / N (uses pure JS DFT for small n). */
  periodogram(x, { fs = 1.0 } = {}) {
    const y = toNumArr(x);
    const n = y.length;
    const half = (n >> 1) + 1;
    const pxx = new Float64Array(half);
    // naive DFT real
    for (let k = 0; k < half; k++) {
      let re = 0, im = 0;
      for (let t = 0; t < n; t++) {
        const ang = -2 * Math.PI * k * t / n;
        re += y[t] * Math.cos(ang);
        im += y[t] * Math.sin(ang);
      }
      pxx[k] = (re * re + im * im) / n;
    }
    const f = Array.from({ length: half }, (_, k) => (k * fs) / n);
    return { f: Array.from(f), Pxx: Array.from(pxx) };
  },
});

// ---- spatial.distance ----
export const spatial = Object.freeze({
  distance: Object.freeze({
    euclidean(u, v) {
      const a = toNumArr(u), b = toNumArr(v);
      let s = 0;
      for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
      return Math.sqrt(s);
    },
    cosine(u, v) {
      const a = toNumArr(u), b = toNumArr(v);
      const num = dot(a, b);
      const den = Math.sqrt(dot(a, a) * dot(b, b));
      return den ? 1 - num / den : 0;
    },
    cityblock(u, v) {
      const a = toNumArr(u), b = toNumArr(v);
      let s = 0;
      for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
      return s;
    },
    chebyshev(u, v) {
      const a = toNumArr(u), b = toNumArr(v);
      let m = 0;
      for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
      return m;
    },
    hamming(u, v) {
      const a = toNumArr(u), b = toNumArr(v);
      let d = 0;
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++;
      return a.length ? d / a.length : 0;
    },
    jaccard(u, v) {
      const a = toNumArr(u), b = toNumArr(v);
      let inter = 0, uni = 0;
      for (let i = 0; i < a.length; i++) {
        const x = a[i] ? 1 : 0, y = b[i] ? 1 : 0;
        inter += x & y; uni += x | y;
      }
      return uni ? 1 - inter / uni : 0;
    },
    minkowski(u, v, p = 2) {
      const a = toNumArr(u), b = toNumArr(v);
      let s = 0;
      for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]) ** p;
      return s ** (1 / p);
    },
    sqeuclidean(u, v) {
      const a = toNumArr(u), b = toNumArr(v);
      let s = 0;
      for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
      return s;
    },
    pdist(X, metric = 'euclidean') {
      const rows = Array.isArray(X[0]) ? X.map(toNumArr) : (() => { throw new TypeError('pdist expects 2-D array'); })();
      const fn = this[metric] || this.euclidean;
      const n = rows.length;
      const out = [];
      for (let i = 0; i < n - 1; i++) for (let j = i + 1; j < n; j++) out.push(fn.call(this, rows[i], rows[j]));
      return out;
    },
    /** Pairwise distances between each pair of the two collections of inputs. */
    cdist(XA, XB, metric = 'euclidean') {
      const A = Array.isArray(XA[0]) ? XA.map(toNumArr) : (() => { throw new TypeError('cdist expects 2-D'); })();
      const B = Array.isArray(XB[0]) ? XB.map(toNumArr) : (() => { throw new TypeError('cdist expects 2-D'); })();
      const fn = this[metric] || this.euclidean;
      return A.map((u) => B.map((v) => fn.call(this, u, v)));
    }
  })
});

// ---- special ----
export const special = Object.freeze({
  erf,
  erfc: (x) => 1 - erf(x),
  gamma(z) {
    const p = [676.5203681218851, -1259.1392167224028, 771.3234287776531, -176.6150291621406,
      12.507343278686905, -0.13857109526572012, 9.984369578019572e-6, 1.5056327351493116e-7];
    if (z < 0.5) return Math.PI / (Math.sin(Math.PI * z) * this.gamma(1 - z));
    z -= 1;
    let x = 0.9999999999998099;
    for (let i = 0; i < p.length; i++) x += p[i] / (z + i + 1);
    const t = z + p.length - 0.5;
    return Math.sqrt(2 * Math.PI) * t ** (z + 0.5) * Math.exp(-t) * x;
  },
  gammaln(z) {
    return Math.log(Math.abs(this.gamma(z)));
  },
  beta(a, b) {
    return Math.exp(this.gammaln(a) + this.gammaln(b) - this.gammaln(a + b));
  },
  factorial(n) {
    n = Math.floor(Number(n));
    if (n < 0) return NaN;
    if (n <= 20) {
      let f = 1;
      for (let i = 2; i <= n; i++) f *= i;
      return f;
    }
    return this.gamma(n + 1);
  },
  comb(n, k) {
    n = Math.floor(Number(n)); k = Math.floor(Number(k));
    if (k < 0 || k > n) return 0;
    k = Math.min(k, n - k);
    let c = 1;
    for (let i = 0; i < k; i++) c = c * (n - i) / (i + 1);
    return Math.round(c);
  },
  logsumexp(a) {
    const x = toNumArr(a);
    if (!x.length) return -Infinity;
    let m = -Infinity;
    for (let i = 0; i < x.length; i++) if (x[i] > m) m = x[i];
    if (!Number.isFinite(m)) return m;
    let s = 0;
    for (let i = 0; i < x.length; i++) s += Math.exp(x[i] - m);
    return m + Math.log(s);
  },

  expit(x) {
    // logistic sigmoid; support array
    if (typeof x === "number") return 1 / (1 + Math.exp(-x));
    return toNumArr(x).map((v) => 1 / (1 + Math.exp(-v)));
  },
  logit(p) {
    const f = (v) => Math.log(v / (1 - v));
    if (typeof p === "number") return f(p);
    return toNumArr(p).map(f);
  },
  zeta(s) {
    const z = Number(s);
    if (z === 1) return Infinity;
    // Bernoulli for even integers small, else series
    if (z > 1) {
      let sum = 0;
      for (let n = 1; n < 200; n++) sum += n ** (-z);
      return sum;
    }
    return NaN;
  },
  softmax(x) {
    const a = toNumArr(x);
    const m = Math.max(...a);
    const e = a.map((v) => Math.exp(v - m));
    const s = sum(e);
    return e.map((v) => v / s);
  },
  /** Digamma (psi) approximation for positive reals. */
  digamma(x) {
    let v = Number(x);
    let result = 0;
    // recurrence to large x
    while (v < 8) {
      result -= 1 / v;
      v += 1;
    }
    const inv = 1 / v;
    const inv2 = inv * inv;
    result += Math.log(v) - 0.5 * inv - inv2 * (1 / 12 - inv2 * (1 / 120 - inv2 / 252));
    return result;
  },
  rel_entr(x, y) {
    // x log(x/y)
    const a = toNumArr(x), b = toNumArr(y);
    const out = [];
    for (let i = 0; i < a.length; i++) {
      if (a[i] === 0) out.push(0);
      else if (b[i] === 0) out.push(Infinity);
      else out.push(a[i] * Math.log(a[i] / b[i]));
    }
    return out;
  },
  kl_div(x, y) {
    return this.rel_entr(x, y);
  },
  binom(n, k) {
    return this.comb(n, k);
  },
});


export const fft = Object.freeze({
  fft: (...args) => fftMod.fft(...args),
  ifft: (...args) => fftMod.ifft(...args),
  rfft: (...args) => fftMod.rfft(...args),
  irfft: (...args) => fftMod.irfft(...args),
  fftfreq: (...args) => fftMod.fftfreq(...args),
});

export const scipy = Object.freeze({
  fft,

  stats,
  linalg,
  integrate,
  optimize,
  interpolate,
  signal,
  spatial,
  special
});
export default scipy;
