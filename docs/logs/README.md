# Versioned development logs

These records capture target-machine validation, quantitative evidence, limitations, and decisions for each implementation version. The original [delivery history](../development_history.md) and [build-environment validation](../validation.json) remain separate historical records.

| Version | Scope | Status | Date (JST) |
|---|---|---|---|
| [v0.1.0](v0.1.0.md) | ARM64 Docker research infrastructure | CPU PASS; native MPS pending | 2026-12-12 |
| [v0.1.1](v0.1.1.md) | Upstream LeVJEPA-Tiny workshop | Synthetic and real-video CPU PASS; scientific validation pending | 2026-12-12 |
| [v0.2.0](v0.2.0.md) | IPAD acquisition and integrity | Subset acquired; standalone gate evidence pending | 2026-12-12 |
| [v0.2.1](v0.2.1.md) | Structural dataset profiling | Structural results available; strict label gate FAIL | 2026-12-12 |
| [v0.2.1.1](v0.2.1.1.md) | Per-sequence annotation parser | Implementation; strict gate pending | 2026-12-12 |
| [v0.2.1.2](v0.2.1.2.md) | Numeric sequence ID normalization | Strict real-data gate PASS; 43 pre-patch tests PASS; updated pytest pending | 2026-12-14 |
| [v0.2.2](v0.2.2.md) | Train-only temporal dynamics | Real-data gate PASS; 114 train sequences; H1 exploratory | 2026-12-14 |
| [v0.2.3](v0.2.3.md) | Temporal sampling design | Real-data gate PASS; 32 policy rows; no policy selected | 2026-12-14 |
| [v0.3.0](v0.3.0.md) | Sequence-aware Video Dataset / DataLoader | 62 tests and real-data gate PASS; 84,350 windows verified | 2026-12-14 |
| [v0.3.1](v0.3.1.md) | Grouped split and leakage QA | 73 tests PASS; real-data gate FAIL (50 cross-partition hashes) | 2026-12-14 |
| [v0.3.1.1](v0.3.1.1.md) | Graph-based data quarantine | 80 tests PASS; derived exact gate PASS (50 to 0); near review pending | 2026-12-14 |
| [v0.3.2](v0.3.2.md) | Experiment tracking and reproducibility harness | 90 tests PASS; registration and independent verification PASS | 2026-12-14 |
| [v0.4.0](v0.4.0.md) | Frozen random ViT-Tiny | 99 tests, actual Encoder smoke and independent artifact verification PASS | 2026-12-14 |
| [v0.4.0.1](v0.4.0.1.md) | Read-only latent covariance decomposition | 106 tests, actual covariance decomposition and artifact verification PASS | 2026-12-14 |
| [v0.4.1](v0.4.1.md) | Pixel, motion and frozen random-feature baselines | Actual baseline run PASS; 114 tests PASS, artifact verification PASS twice | 2026-12-14 |
| [v0.4.2](v0.4.2.md) | Frozen DINOv2 visual control | 121 tests, inference and artifact verification PASS | 2026-12-14 |
| [v0.5.0](v0.5.0.md) | Bounded LeVJEPA fit-only training | 129 tests, fit training and artifact verification PASS; domain concentration warning; scientific QA pending | 2026-12-14 |
| [v0.5.0.1](v0.5.0.1.md) | Matched concentration diagnostics | 138 tests, concentration diagnostics and artifact verification PASS; scientific QA pending | 2026-12-14 |
| [v0.5.0.2](v0.5.0.2.md) | SIGReg weight ablation | 148 tests, four-arm execution and artifact verification PASS | 2026-12-14 |
| [v0.5.0.3](v0.5.0.3.md) | Frozen masked-view ECF diagnostics | 158 tests, ECF diagnostics and artifact verification PASS; scientific QA pending | 2026-12-14 |
| [v0.5.0.4](v0.5.0.4.md) | View / token sampling ablation | 168 tests, four-arm execution and artifact verification PASS; scientific QA pending | 2026-12-14 |
| [v0.5.1](v0.5.1.md) | Matched fit-only representation assessment | 178 tests and nine-condition assessment PASS; separate artifact verification status pending | 2026-12-14 |
| [v0.6.0](v0.6.0.md) | Causal latent dynamics baselines | 188 tests, causal prediction and artifact verification PASS; scientific QA pending | 2026-12-14 |
| [v0.6.1](v0.6.1.md) | Lightweight nonlinear latent predictor | 199 tests, nine-condition execution, parent replay and standalone verification PASS; scientific QA pending | 2026-12-14 |
| [v0.6.2](v0.6.2.md) | Nested predictive residual diagnostics | 211 tests, nested residual execution, parent replay and standalone verification PASS; scientific QA pending | 2026-12-14 |
| [v0.6.2.1](v0.6.2.1.md) | Data quality review support | 230 tests and actual packet generation PASS; standalone verification PASS; human review pending | 2026-12-14 |
| [v0.6.2.2](v0.6.2.2.md) | Extended temporal similarity diagnostics | 244 tests, 458-pair execution and standalone verification PASS; scientific review pending | 2026-12-14 |
| [v0.7.0](v0.7.0.md) | Sim-to-real latent predictor transfer | 259 tests, execution and standalone verification PASS; scientific review pending | 2026-12-14 |

For future versions, use one Markdown file per version with: objective, environment/provenance, implementation, reproduction commands, run IDs, results, gate status, limitations, and decision/next step. Distinguish execution integrity from scientific hypothesis validation. Record only observed results; mark unverified items explicitly. Keep large artifacts, external data, credentials and machine-specific private paths out of the logs.

For algorithm-bearing versions, include a mathematical or procedural specification tied to implementation, with assumptions, hyperparameters, validation conditions and limitations. Use GitHub-compatible fenced `math` blocks for display equations and dollar-plus-backtick delimiters for inline math. Preserve original execution evidence and distinguish retrospective documentation from new experimental results.

[v0.7.1 — Robustness and ablations](v0.7.1.md): 274 tests, execution and standalone verification PASS; scientific gate pending.

[v0.8.0 — Independent QA](v0.8.0.md): 291 tests, independent audit and standalone verification PASS; locked test blocked.

[v0.8.1 — Resource and portability](v0.8.1.md): 302 tests, Docker CPU resource run and standalone verification PASS; native MPS unverified.

[v0.9.0 — Integrated research demo](v0.9.0.md): 319 tests, generation and standalone verification PASS; initial browser rendering observed; interactive smoke check unreported.

[v1.0.0 — Research release](v1.0.0.md): 338 tests, release generation, archive/aggregate replay and standalone verification PASS; CPU engineering release complete; scientific gate locked (2026-12-15 JST).
