# Security policy

Please do not report security vulnerabilities in public issues. Use GitHub's private vulnerability reporting feature for this repository, if enabled, or contact the maintainers privately.

This project is a numerical library and does not intentionally execute user-supplied source code. Worker tasks use structured-clone messaging; applications should still validate untrusted inputs and apply their own resource limits, especially for large arrays or computationally expensive workloads.

Supported runtime baseline: Node.js 20+ and modern browsers with ES modules and Web Workers.
