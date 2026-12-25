#!/usr/bin/env node
/**
 * Syntax-check every first-party JavaScript module.
 *
 * A recursive check avoids the hand-maintained, duplicate-prone list that
 * previously allowed newly added files to bypass CI syntax validation.
 */
import { readdirSync } from "node:fs";
import { join, relative } from "node:path";
import { spawnSync } from "node:child_process";

const root = process.cwd();
const ignored = new Set([".git", "node_modules", "coverage", "dist"]);
const extensions = new Set([".js", ".mjs", ".cjs"]);
const files = [];

function collect(directory) {
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    if (entry.isDirectory()) {
      if (!ignored.has(entry.name)) collect(join(directory, entry.name));
    } else if (entry.isFile() && extensions.has(entry.name.slice(entry.name.lastIndexOf(".")))) {
      files.push(join(directory, entry.name));
    }
  }
}

for (const directory of ["src", "tests", "scripts", "benchmarks"]) {
  collect(join(root, directory));
}
files.sort();

const failures = [];
for (const file of files) {
  const result = spawnSync(process.execPath, ["--check", file], {
    cwd: root,
    encoding: "utf8"
  });
  if (result.status !== 0) {
    failures.push({ file: relative(root, file), output: `${result.stdout}${result.stderr}`.trim() });
  }
}

if (failures.length) {
  for (const failure of failures) {
    process.stderr.write(`\n${failure.file}\n${failure.output}\n`);
  }
  process.stderr.write(`\n${failures.length}/${files.length} files failed syntax checks.\n`);
  process.exitCode = 1;
} else {
  process.stdout.write(`Syntax OK: ${files.length} JavaScript files checked.\n`);
}
