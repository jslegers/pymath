/** List expansion tests and examples for docs. */
import { readdirSync } from 'node:fs';
const tests = readdirSync('tests').filter((f) => /v\d+-expansion\.test\.js$/.test(f)).sort();
const examples = readdirSync('examples').filter((f) => f.endsWith('.mjs')).sort();
const changelogs = readdirSync('changelogs').filter((f) => f.startsWith('CHANGELOG')).sort();
console.log(JSON.stringify({ expansion_tests: tests, examples, changelogs }, null, 2));
