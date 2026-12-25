# PyMath v20.2 — npm CI Install Fix

- Fixed GitHub Actions installation failure caused by running `npm ci` without a committed `package-lock.json` or `npm-shrinkwrap.json`.
- Performance workflow now runs `npm install --no-audit --no-fund`, which resolves the declared `package.json` dependencies on the runner.
- Bumped package version to 1.0.2.

## Notes

The repository does not currently commit a dependency lockfile, so installs are not fully lockfile-reproducible. A future dependency-management change can add and maintain a generated `package-lock.json`, at which point the workflow can safely return to `npm ci`.
