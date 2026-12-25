# PyMath v20.1 — Performance CI reliability

- Changed GitHub-hosted CI to collect and upload benchmark reports without treating
  noisy cross-run timing changes as correctness failures.
- Kept strict 20% regression enforcement available as an opt-in for dedicated
  self-hosted runners with matched hardware and benchmark configuration.
- Documented baseline comparability requirements in `docs/PERFORMANCE-CI.md`.
