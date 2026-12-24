import math, { Matrix, Complex, integrate, fft, ifft, np } from "../src/index.js";

// Scalar math & BigInt combinatorics
console.log("hypot(3, 4, 12):", math.hypot(3, 4, 12));
console.log("factorial(25n):", math.factorial(25n).toString());

// Dense Matrix solve & determinant
const A = Matrix.from([[2, 1], [5, 3]]);
console.log("det(A):", A.determinant(), "solve:", A.solve([1, 2]));

// Integration & FFT round-trip
console.log("integrate x^2 [0,1]:", integrate((x) => x * x, 0, 1));
const spectrum = fft([1, 0, 0, 0].map((v) => new Complex(v, 0)));
const restored = ifft(spectrum);
console.log("FFT round-trip re[0]:", restored[0].re);

// NumPy-style broadcasting & .npy round-trip
const grid = np.arange(1, 7).reshape(2, 3);
const shifted = np.add(grid, [10, 20, 30]);
const decoded = np.decodeNPY(np.encodeNPY(shifted));
console.log("NPY round-trip:", decoded.toArray());
