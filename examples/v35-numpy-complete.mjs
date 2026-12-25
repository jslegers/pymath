/**
 * pymath v35 — NumPy feature-completeness tour
 * Run: node examples/v35-numpy-complete.mjs
 */
import np, {
  identity, tri, tril, rot90, append, log2, greater, logical_and,
  column_stack, hsplit, linalg, heaviside, degrees, arctan2
} from '../src/science/ndarray.js';

console.log('identity\n', identity(3).toArray());
console.log('tri\n', tri(4).toArray());
console.log('rot90\n', rot90([[1, 2, 3], [4, 5, 6]]).toArray());
console.log('log2', log2([1, 2, 4, 8, 16]).toArray());
console.log('greater', greater([1, 5, 3], [2, 2, 2]).toArray());
console.log('heaviside', heaviside([-2, 0, 3]).toArray());
console.log('degrees(pi)', degrees([Math.PI]).toArray()[0]);

const A = [[3, 1], [1, 2]];
const b = [9, 8];
console.log('solve Ax=b', linalg.solve(A, b).toArray());
console.log('det A', linalg.det(A));
console.log('A^{-1}\n', linalg.inv(A).toArray());
console.log('||(3,4)||', linalg.norm([3, 4]));

console.log('column_stack\n', column_stack([[1, 2, 3], [10, 20, 30]]).toArray());
console.log('hsplit', hsplit([[1, 2, 3, 4], [5, 6, 7, 8]], 2).map((a) => a.toArray()));
