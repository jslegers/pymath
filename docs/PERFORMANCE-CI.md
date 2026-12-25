# Performance CI policy

The hosted GitHub Actions workflow records benchmark artifacts but does not gate
merges on timing. GitHub-hosted runners are shared infrastructure: CPU contention,
virtualization, thermal limits, and host placement can shift all benchmark results,
including the JavaScript reference implementation. A cross-run 20% threshold on
those runners can therefore produce false positives.

To enforce performance regressions, use a dedicated self-hosted runner with a fixed
CPU model, power policy, Node.js version, OS image, and low background load. Set the
repository variable `PYMATH_ENFORCE_PERF=true` and provide `.bench-baseline.json`
from the same runner class and benchmark configuration. The existing
`PYMATH_MAX_SLOWDOWN` setting controls the threshold (default 1.20).

Always compare matching benchmark names, Node versions, matrix sizes, repeat counts,
and runner hardware. Treat benchmark reports as evidence, not as a substitute for
profiling. Do not refresh a baseline merely to silence a regression without first
investigating it.

## Dependency installation

The repository currently has no committed `package-lock.json` or `npm-shrinkwrap.json`. GitHub Actions must therefore use `npm install --no-audit --no-fund`; `npm ci` intentionally fails without a supported lockfile. If a generated lockfile is committed in a future release, switch the workflow back to `npm ci` to obtain reproducible clean installs.
