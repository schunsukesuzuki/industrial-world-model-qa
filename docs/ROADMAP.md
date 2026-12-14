# Development roadmap

Baseline: 2026-12-12 JST / v0.2.2; v0.2.3 implementation update. See [milestones](MILESTONES.md), [architecture](ARCHITECTURE.md) and [hypotheses](RESEARCH_HYPOTHESES.md).

## Scope and sequencing

Build from verified data and inexpensive controls toward a lightweight predictive visual model and independent anomaly-evaluation harness. Use IPAD S01 (synthetic) and R01 (real) initially, the locked LeVJEPA-Tiny workshop components, and Mac Studio CPU/native MPS where validated. Expand devices or datasets only after the core pipeline is defensible. No production service, commercial license clearance, or safety certification is implied.

| Version | Scope | Status / exit evidence |
|---|---|---|
| v0.1.0 | Research environment | Docker CPU PASS reported; native MPS unverified |
| v0.1.1 | Locked LeVJEPA workshop | Synthetic and Walking Tours CPU PASS reported; scientific quality untested |
| v0.2.0 | IPAD acquisition | Subset available and manifest verification reported; standalone acquisition gate not supplied |
| v0.2.1 | Structural profiling | 150 sequences / 24,402 frames reported; original strict label gate FAIL |
| v0.2.1.1 | Per-sequence label parser | Superseded by v0.2.1.2; strict gate PASS; post-patch pytest pending |
| v0.2.1.2 | Numeric sequence ID normalization | Strict real-data gate PASS; semantic alignment and post-patch pytest pending |
| v0.2.2 | Train-only temporal dynamics | Real-data PASS; R01 0/34, S01 49/80 candidates; H1 exploratory |
| v0.2.3 | Temporal sampling design | Real-data PASS; 32 policy rows, 1,824 sequence-policy rows; no policy selected |
| v0.3.0 | Sequence-aware Video Dataset / DataLoader | 62 tests and real-data gate PASS; 84,350 windows verified; all 10 sampling counts and batch replays match |
| v0.3.1 | Split isolation and leakage QA | 73 tests PASS; exact overlap gate FAIL (50 hashes); split lock and fit-only revalidation blocked |
| v0.3.1.1 | Graph-based data quarantine | 80 tests PASS; derived exact gate PASS; 2 videos / 252 frames quarantined; near review pending |
| v0.3.2 | Experiment tracking | 90 tests PASS; registration and independent replay PASS; model-specific extension pending |
| v0.4.0 | Random ViT-Tiny representation | 99 tests, fit-only Encoder smoke and sealed record verification PASS; comparative QA pending |
| v0.4.0.1 | Latent covariance diagnostics | Added decision: separate pooled, within- and between-device variation using saved v0.4.0 features; 106 tests, covariance decomposition and artifact verification PASS; comparative QA pending |
| v0.4.1 | Anomaly baselines | Implemented: common fit-only sequence-excluded pooled/device score interface, exact pixel replay and actual 192-score run PASS; 114 tests PASS, artifact verification PASS twice; comparative QA blocked |
| v0.4.2 | Pretrained visual control | Added frozen DINOv2 frame CLS mean; 121 tests, inference and artifact verification PASS; comparative QA blocked |
| v0.5.0 | Industrial self-supervised representation | Implemented bounded fit-only presumed-normal smoke, matched random initialization, checkpoint and covariance QA; 129 tests, fit training and artifact verification PASS; domain concentration warning; scientific QA pending |
| v0.5.0.1 | Representation concentration diagnostics | Matched trace ratios, CKA, normalized reversal and optional projector reconstruction; 138 tests, concentration diagnostics and artifact verification PASS; scientific QA pending |
| v0.5.0.2 | SIGReg weight ablation | Four matched arms and strict baseline replay; 148 tests, four-arm execution and artifact verification PASS |
| v0.5.0.3 | Frozen masked-view ECF diagnostics | Matched B=4,8,16,32 and finite-cohort reference; 158 tests, ECF and artifact verification PASS |
| v0.5.0.4 | View / token sampling ablation | Four matched arms and strict baseline replay; 168 tests, four-arm execution and artifact verification PASS; scientific QA pending |
| v0.5.1 | Representation assessment | Implemented fit-only nine-condition assessment with device identity, within-device geometry, motion proxy and temporal lag; 178 tests and nine-condition assessment PASS; separate artifact verification status pending; held-out assessment deferred until review |
| v0.6.0 | Latent dynamics baseline | Implemented causal-prefix audit, persistence, constant velocity and direct dual ridge, fit-only video-excluded evaluation; 188 tests, causal prediction and artifact verification PASS; scientific QA pending |
| v0.6.1 | Lightweight latent predictor | Fold-local PCA, mean displacement, matched linear/RBF ridge and shifted-target control; sealed v0.6.0 score replay; 199 tests, nine-condition execution, parent replay and standalone verification PASS; scientific QA pending |
| v0.6.2 | Predictive residual diagnostics | Nested fit-only reference residuals, robust MAD, rank and horizon aggregation implemented; 211 tests, nested residual execution, parent replay and standalone verification PASS; scientific QA pending; validation calibration deferred until review |
| v0.6.2.1 | Data quality review support | Implemented: read-only review packet, local temporal diagnostics, clip timelines and sealed evidence; 230 tests and actual review packet generation PASS (458 pairs, 32 clips); standalone verification PASS; human review pending |
| v0.6.2.2 | Extended temporal similarity diagnostics | Implemented: multi-anchor 16/32-frame windows, bounded lag and motion-weighted review; 244 tests, 458-pair execution and standalone verification PASS; scientific review pending |
| v0.7.0 | Sim-to-real transfer | Implemented exploratory frozen-latent predictor transfer: matched total updates, real-exposure control, all nine conditions; 259 tests, execution and standalone verification PASS; scientific review pending |
| v0.7.1 | Robustness and ablations | 274 tests, 20-config nine-condition execution, parent/full-budget replay and standalone verification PASS; H5 not supported overall; scientific gate pending |
| v0.8.0 | Independent QA and locked test evaluation | 291 tests, independent fit-only audit and standalone verification PASS; artificial frame/event fixture PASS; official test remains locked |
| v0.8.1 | Resource and portability evaluation | 302 tests, Docker CPU resource/QA timing, sealed replay, float32 parity and standalone verification PASS; native MPS unverified |
| v0.9.0 | Integrated research demo | 319 tests, demo generation and standalone verification PASS; initial browser rendering observed; interactive smoke check unreported |
| v1.0.0 | Research release | 338 tests, 111-file source archive, aggregate replay, release generation and standalone verification PASS; CPU engineering release complete; scientific gate locked |

v1.0.0 is the final planned engineering milestone and has passed the Docker CPU release gate. Scientific evaluation remains a separate future research program. Prefer the simplest adequate baseline; do not introduce large models, orchestration infrastructure or a service layer merely to satisfy a version number. Changes to version allocations require a recorded decision.

## v0.2.3 immediate work

Compare clip lengths 4, 8, 16, 32 and strides 1, 2, 4, 8. Use train sequences and v0.2.2 artifacts; verify source provenance and configuration. Evaluate valid window coverage for short videos, span relative to accepted period candidates, stride-related loss of temporal signal and aliasing risk, sparse/full patch token budgets and an attention-cost proxy. Report no-period/insufficient-data cases, per-device distributions and Pareto candidates rather than assuming one universal winner. Do not claim empirical information retention from a formula alone: specify and measure a proxy, its reconstruction assumptions and limitations. Freeze a candidate policy before downstream validation; if evidence is inconclusive, retain the workshop 8/2 baseline as an explicitly unvalidated comparator, not an optimum.

## Dependency and decision rules

- Data rights and structural integrity precede use; updated label and semantic-alignment verification must precede scored anomaly evaluation.
- Train-only exploratory dynamics may proceed independently of missing test labels; no test-derived sampling or thresholds.
- v0.3.1 defines the downstream split lock. Earlier exploratory analyses may include all official train videos; report that exposure and do not claim an untouched validation cohort for those exploratory choices. For confirmatory selection rerun train-only fitting under the locked split or use a fresh held-out cohort.
- Compare non-predictive and predictive baselines before increasing model capacity.
- Gate failures, abstentions and null results are valid outcomes. Record corrective decisions or stop the branch rather than inventing improvements.
- Phys-AD is a possible later external validation dataset, contingent on rights, compatible labels and an independent protocol. Do not conflate cross-dataset testing with IPAD sim-to-real.
- No hard calendar deadlines or assumed compute budgets beyond the actual target-machine constraints. Measure before scaling.

See [versioned logs](logs/README.md) for historical evidence and [milestones](MILESTONES.md) for phase exit conditions.
