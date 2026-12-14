# Common development and research rules

Applies to all subsequent versions. These rules govern the research harness, not external industrial deployment.

## Engineering and versioning

- Maintain a dedicated remote branch named `vX.Y.Z` (or the actual patch version, e.g. `v0.2.1.2`) for each implementation milestone. Create the next version branch from the latest integrated baseline, commit implementation, tests and versioned evidence there, and integrate into `main` without rewriting history. Publish both refs; verify them and retain older version branches. Historical branches created retrospectively on 2026-12-14 preserve existing commit boundaries: v0.1.0/v0.1.1 and v0.2.0/v0.2.1 share snapshots; the v0.2.1.2 fix was made after v0.2.3 implementation. Do not represent these as isolated releases. Subsequent validation evidence may be added to the corresponding version branch and main without importing later implementation into older branches.

- Work in small, independently verifiable increments. Each implementation version has a defined objective, algorithm, tests, CLI, expected artifacts, gate and versioned log. Update pyproject/README/log index consistently when applicable. Documentation-only commits do not advance implementation version.
- Keep main runnable; use focused commits and non-force updates. Pull fast-forward before local experiments, inspect diffs and do not overwrite uncommitted changes. Record changed assumptions or architecture in the version log; do not silently change the upstream model or a previously evaluated configuration.
- Prefer existing tested components and minimal dependencies. Current research environment is PyTorch/NumPy/Pillow/Matplotlib in ARM64 Docker; MPS is native macOS only. No JAX rewrite, distributed training or service framework without a specific evidence-based need. No automatic backend fallback in benchmarked experiments.
- Pin upstream revision and top-level dependencies; record actual environment and complete installed versions. Seeds alone do not ensure bitwise reproducibility across backends. Preserve checkpoint hashes and exact tensor readback where applicable.
- Unit tests cover positive and negative paths, shape/dtype, boundary conditions, invalid data, reproducibility and finite numerics. Synthetic fixtures establish execution correctness, not scientific performance. Run target-machine tests and actual-data gates before marking complete. If unable to execute, state that explicitly.

## Research integrity and gates

- Separate implementation status, execution PASS/FAIL, data readiness, and hypothesis supported/not supported/inconclusive. Missing gate is incomplete, not PASS. Preserve failure reports and do not relax requirements simply to obtain PASS.
- Define hypothesis, comparison, primary metric, controls, data split and decision criterion before confirmatory evaluation. Change one major factor at a time; record unavoidable confounders. Report all seeds and negative results. Use held-out evidence and group-aware uncertainty; do not treat overlapping frames as IID.
- Use train-only fitting and sampling selection; validation for model/threshold selection; locked test for final evaluation. No test-derived hyperparameters or silent data leakage. Earlier exploratory data exposure is documented and addressed in the confirmatory protocol.
- Maintain identical comparison support, preprocessing, horizon and score orientation wherever possible. Record abstentions, invalid inputs, warm-up and missing labels as missing with reason. Never convert them to normal labels or zeros merely to simplify evaluation.
- Use simple controls first, then increase complexity only if the evidence warrants it. Runtime, memory and FLOPs proxies must be labeled and distinguished from measured quantities. No unsupported extrapolation from smoke tests to physical safety, generalization or production readiness.

## Data and security

- Review source and dataset/model license for intended use. Third-party mirrors, usage notes, code licenses and website licenses do not automatically confer rights to use or redistribute underlying data. Research use only; commercial use requires separate review.
- Keep data, weights, caches, local artifacts and credentials outside Git; preserve safe metadata and summarized metrics. Verify archive and file integrity, split and manifest hashes, and do not change an acquired subset in place. Hash equality does not prove source authenticity.
- No destructive cleanup, global permission changes or dependency/OS upgrades without a separate explicit decision. Prefer reversible local changes and backup as needed. Never place tokens, private paths or sensitive raw media in logs.
- Review actual label shape, values, coverage, temporal and semantic correspondence. Distinguish the assumption of normal training frames from independently validated labels.

## Artifact contract

Each new experimental run should emit a unique UTC run directory. The following are required when applicable (existing older versions may emit a subset; add missing fields prospectively rather than fabricate them):

| Artifact | Required content |
|---|---|
| experiment.json | Version, code commit or dirty state, config, seeds, model/data/split identities |
| environment.json | Runtime, dependencies, backend, device, resource context |
| metrics.jsonl or CSV | Raw measured values, units, counts and status |
| report.md / plots | Summary, denominators, missingness, uncertainty where appropriate |
| gate.json | Explicit execution status, version, elapsed time, results or exception |
| checkpoint + digest | Model state, relevant optimizer/config; restoration scope disclosed |

Use atomic publication for key JSON records where practical. Do not overwrite old run artifacts; cross-reference previous run IDs. Store scientifically meaningful summaries in versioned logs and link the exact config/commit. v0.3.2 introduces pinned local derived-cohort registration and replay verification. Model-specific records and comparison protocols are future extensions; keep unobserved fields null. A record digest must be independently retained; the local files are tamper-evident against that pin, not WORM storage.

## Documentation standard

For every version record objective/hypothesis, mathematical formulation or procedural contract, assumptions, algorithm, hyperparameters, test/CLI reproduction, gate criteria, observed results, limitations and next decision. Keep historical observations unchanged; append corrections or new evidence with date and run ID.

Use GitHub fenced math blocks for display equations and dollar-plus-backtick delimiters for inline math. Use continuous Markdown tables (no blank rows inside). Prefer English repository documentation for international review, consistent with the existing logs. Check links and source-to-equation correspondence. Do not claim browser rendering or target-machine execution unless actually verified.

## Definition of done

A version can be marked implementation complete when code, fixtures, CLI and docs are committed. It can be marked execution complete only with recorded successful applicable gates on the target environment. A research milestone requires its own evidence and decision, including negative results if the hypothesis is not supported. Keep these statuses visible in [logs](logs/README.md) and [milestones](MILESTONES.md).
