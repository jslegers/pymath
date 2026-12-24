#!/usr/bin/env node
/**
 * Generate the public Math, NumPy, and pandas API reference from the shipped modules.
 * Run with `npm run docs:api`. The pre-commit hook refreshes and stages these files.
 */
import { writeFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..");
const load = async (path) => import(new URL(path, `file://${root}/`));

const mathModules = [
  ["Integer helpers", "./src/core/integer.js"],
  ["Floating-point helpers", "./src/core/floating.js"],
  ["Python-compatible math helpers", "./src/core/python-math.js"],
];
const mathRows = [];
for (const [section, path] of mathModules) {
  const mod = await load(path);
  for (const [name, value] of Object.entries(mod)) {
    if (typeof value === "function") mathRows.push({ section, name, kind: "Function", description: mathDescription(name) });
  }
}
const ndarray = await load("./src/science/ndarray.js");
const dataframe = await load("./src/science/dataframe.js");

function mathDescription(name) {
  const descriptions = {
    factorial: "Return n factorial; accepts safe integers and BigInt.",
    gcd: "Return the greatest common divisor of the supplied integers.",
    lcm: "Return the least common multiple of the supplied integers.",
    isqrt: "Return the integer square root of a nonnegative integer.",
    comb: "Return the number of k-combinations of n items.",
    perm: "Return the number of ordered k-permutations of n items.",
    fsum: "Accurately sum an iterable of JavaScript numbers.",
    hypot: "Return the Euclidean norm of the supplied coordinates.",
    dist: "Return the Euclidean distance between two points.",
    isclose: "Compare two numbers using relative and absolute tolerances.",
    modf: "Split a number into fractional and integral parts.",
    fmod: "Return the remainder using JavaScript remainder semantics.",
    frexp: "Decompose a number into a fraction and a base-two exponent.",
    ldexp: "Multiply a number by a power of two.",
    ulp: "Return the spacing to the next representable number at x.",
    nextafter: "Step toward y by a requested number of representable values.",
    fma: "Return x*y+z, using Math.fma when available.",
    sumprod: "Return the sum of pairwise products from two iterables.",
    fabs: "Return the absolute value of a real number.",
    prod: "Return the product of an iterable.",
    lgamma: "Return the natural logarithm of the absolute gamma function.",
    gamma: "Return the gamma function.",
    erf: "Return the Gaussian error function.",
    erfc: "Return the complementary error function.",
    remainder: "Return the IEEE-style remainder using ties-to-even quotient rounding.",
    exp2: "Return 2 raised to x.",
    log2: "Return the base-two logarithm.",
    log10: "Return the base-ten logarithm.",
    log1p: "Return log(1+x), preserving precision for small x.",
    acosh: "Return the inverse hyperbolic cosine.",
    atanh: "Return the inverse hyperbolic tangent.",
    asin: "Return the inverse sine.",
    acos: "Return the inverse cosine.",
    pow: "Raise x to the power y with math-compatible domain checks.",
  };
  return descriptions[name] ?? `Public numerical helper ${name}.`;
}


import fs from "node:fs";
const sigMap = new Map();
function collectSigs(filePath, classPrefix = "") {
  const src = fs.readFileSync(filePath, "utf8");
  for (const m of src.matchAll(/export\s+(?:async\s+)?function\s+([A-Za-z0-9_$]+)\s*\(([^)]*)\)/g)) {
    sigMap.set(m[1], `(${m[2].trim()})`);
  }
  for (const m of src.matchAll(/export\s+const\s+([A-Za-z0-9_$]+)\s*=\s*(?:async\s*)?\(([^)]*)\)\s*=>/g)) {
    sigMap.set(m[1], `(${m[2].trim()})`);
  }
  for (const cm of src.matchAll(/class\s+(NDArray|Series|DataFrame)\b[^{]*\{/g)) {
    const cname = cm[1];
    let depth = 1, i = cm.index + cm[0].length;
    while (i < src.length && depth > 0) {
      if (src[i] === "{") depth++;
      else if (src[i] === "}") depth--;
      i++;
    }
    const body = src.slice(cm.index + cm[0].length, i - 1);
    for (const mm of body.matchAll(/^\s*(?:static\s+)?(?:get\s+|set\s+)?([A-Za-z0-9_$]+)\s*\(([^)]*)\)\s*\{/gm)) {
      const mname = mm[1];
      if (["if", "for", "while", "switch", "catch"].includes(mname)) continue;
      sigMap.set(`${cname}.${mname}`, `(${mm[2].trim()})`);
      if (!sigMap.has(mname)) sigMap.set(mname, `(${mm[2].trim()})`);
    }
  }
}
collectSigs(resolve(root, "src/science/ndarray.js"));
collectSigs(resolve(root, "src/science/dataframe.js"));

function describe(name, group) {
  const map = {
    NDArray: "N-dimensional typed-array container with shape-aware operations and shared-buffer views.",
    array: "Construct an NDArray from nested array-like input.",
    asarray: "Convert input to an NDArray, avoiding a copy when possible.",
    zeros: "Create an array filled with zeros.",
    ones: "Create an array filled with ones.",
    full: "Create an array filled with a scalar value.",
    arange: "Create evenly spaced values over a half-open interval.",
    linspace: "Create evenly spaced values over a closed interval.",
    eye: "Create a two-dimensional identity matrix.",
    Random: "Seedable pseudo-random number generator.",
    random: "Default random-number generator instance.",
    default_rng: "Create a seeded random-number generator.",
    encodeNPY: "Encode an NDArray as a NumPy .npy byte sequence.",
    decodeNPY: "Decode a NumPy .npy byte sequence into an NDArray.",
    DataFrame: "Column-oriented tabular data structure with pandas-inspired operations.",
    Series: "One-dimensional labeled data structure with missing-value and rolling operations.",
    readCSV: "Parse CSV text into a DataFrame.",
    concat: "Concatenate DataFrames row-wise.",
    merge: "Join two DataFrames using one or more key columns.",
    pandas: "Namespace containing the pandas-compatible DataFrame and Series API.",
  };
  if (map[name]) return map[name];
  const sig = sigMap.get(`${group}.${name}`) || sigMap.get(name);
  const argsText = sig ? `Arguments: \`${name}${sig}\`.` : "Arguments: see source signature.";
  return `${group} operation ${name}. ${argsText} See implementation edge-case behavior.`;
}

function methodNames(klass) {
  return Object.getOwnPropertyNames(klass.prototype)
    .filter((name) => name !== "constructor" && !name.startsWith("_"))
    .map((name) => {
      const descriptor = Object.getOwnPropertyDescriptor(klass.prototype, name);
      return { name, kind: descriptor.get ? "Getter" : "Method" };
    });
}
function rowsFor(module, group) {
  return Object.entries(module)
    .filter(([name, value]) => name !== "default" && (typeof value === "function" || (value && typeof value === "object")))
    .map(([name, value]) => ({ name, kind: typeof value === "function" ? "Function / class" : "Namespace / object", description: describe(name, group), value }));
}
function table(rows) {
  return ["| API | Kind | Description |", "|---|---|---|", ...rows.map(({name,kind,description}) => `| \`${name}\` | ${kind} | ${description.replaceAll("|","\\|")} |`)].join("\n");
}
const npRows = rowsFor(ndarray, "NumPy");
const pandasRows = rowsFor(dataframe, "pandas");
const math = `# Math API reference\n\nGenerated from the public numerical helper modules. The main package entry point also exposes JavaScript's standard \`Math\` functions, constants \`e\`, \`pi\`, \`tau\`, \`inf\`, and \`nan\`, plus degree/radian conversion and floating-point predicates.\n\n${[...new Set(mathRows.map(r=>r.section))].map(section => `## ${section}\n\n${table(mathRows.filter(r=>r.section===section))}`).join("\n\n")}\n\n## Additional top-level Math exports\n\nThe package default export includes the native functions \`acos\`, \`acosh\`, \`asin\`, \`asinh\`, \`atan\`, \`atan2\`, \`atanh\`, \`cbrt\`, \`ceil\`, \`cos\`, \`cosh\`, \`exp\`, \`expm1\`, \`floor\`, \`log\`, \`log10\`, \`log1p\`, \`log2\`, \`pow\`, \`sin\`, \`sinh\`, \`sqrt\`, \`tan\`, \`tanh\`, \`trunc\`, and \`abs\`. It also provides \`degrees\`, \`radians\`, \`copysign\`, \`isfinite\`, \`isinf\`, \`isnan\`, and \`backend\` (WASM loading and batch operations).\n`;
const numpy = `# NumPy API reference\n\nThis is the public API exported by \`pymath/numpy\` and the package's \`np\` namespace. The implementation is NumPy-inspired; it does not claim complete NumPy compatibility.\n\n${table(npRows)}\n\n## NDArray instance API\n\n${table(methodNames(ndarray.NDArray).map(x=>({...x,description:describe(x.name,"NDArray")})))}\n\n## Compatibility notes\n\n- Arrays use typed-array storage and expose shape/dtype metadata.\n- Basic indexing, reshape, and transpose can return shared-buffer views.\n- Broadcasting and supported dtypes are defined by the implementation; unsupported dtype names and incompatible shapes throw.\n- \`diff\` currently supports one-dimensional input. Some convenience operations intentionally have narrower behavior than NumPy.\n`;
const pandasDoc = `# pandas API reference\n\nThis is the public API exported by \`pymath/pandas\`. It is a pandas-inspired JavaScript implementation, not a complete pandas port.\n\n${table(pandasRows)}\n\n## Series instance API\n\n${table(methodNames(dataframe.Series).map(x=>({...x,description:describe(x.name,"Series")})))}\n\n## DataFrame instance API\n\n${table(methodNames(dataframe.DataFrame).map(x=>({...x,description:describe(x.name,"DataFrame")})))}\n\n## Supported behavior notes\n\n- DataFrame construction accepts record arrays and column-oriented objects.\n- Missing values include \`null\`, \`undefined\`, and numeric \`NaN\`.\n- Grouping, joins, rolling calculations, resampling, CSV, JSON, and Arrow operations are available where exposed by the implementation.\n- Date/time, aggregation, and join options are intentionally limited to the rules implemented in this package.\n`;
await Promise.all([
  writeFile(resolve(root, "docs/MATH-API.md"), math),
  writeFile(resolve(root, "docs/NUMPY-API.md"), numpy),
  writeFile(resolve(root, "docs/PANDAS-API.md"), pandasDoc),
]);
console.log("Generated docs/MATH-API.md, docs/NUMPY-API.md, and docs/PANDAS-API.md");
