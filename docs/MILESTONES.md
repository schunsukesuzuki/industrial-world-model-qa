# Research milestones and acceptance gates

Baseline: 2026-12-12 JST, v0.2.2. Milestones are evidence-based, not calendar promises. Status derives from [versioned logs](logs/README.md); the plan is not proof of completion.

| Milestone | Versions | Status at baseline | Required exit evidence |
|---|---|---|---|
| M0 — Environment and upstream integration | v0.1.0–v0.1.1 | CPU scope passed (reported) | Unit tests, finite training and exact checkpoint readback; native MPS separate |
| M1 — Authorized data and temporal foundation | v0.2.0–v0.2.3 | In progress | Dataset provenance, strict label validation, training-only dynamics, defensible sampling comparison |
| M2 — Reproducible video data pipeline | v0.3.0–v0.3.2 | v0.3.0 execution PASS; v0.3.1 tests PASS, real-data overlap gate FAIL; v0.3.1.1 derived exact gate PASS; v0.3.2 tracking PASS; near review pending | Sequence-safe dataset, locked splits, leakage audit and immutable run metadata |
| M3 — Baseline and representation quality | v0.4.0–v0.5.1 | v0.4.0 execution PASS; v0.4.0.1 covariance diagnostics and artifact verification PASS; v0.4.1 actual baseline PASS; 114 tests PASS, artifact verification PASS twice; v0.4.2 121 tests, inference and artifact verification PASS; v0.5.0 training implementation, 129 tests, fit training and artifact verification PASS; domain concentration warning; scientific QA pending; v0.5.0.1 diagnostics implemented, 138 tests, concentration diagnostics and artifact verification PASS; scientific QA pending; v0.5.0.2 fixed-seed weight screening implemented, 148 tests, four-arm execution and artifact verification PASS; v0.5.0.3 frozen ECF study, 158 tests and artifact verification PASS; v0.5.0.4 view/token screening implemented, 168 tests, four-arm execution and artifact verification PASS; scientific QA pending; v0.5.1 fit-only representation assessment implemented, 178 tests and nine-condition assessment PASS; separate artifact verification status pending; held-out comparative QA blocked | Reproducible controls and held-out representation diagnostics |
| M4 — Predictive visual dynamics | v0.6.0–v0.6.2.2 | Implementation and fit-only execution PASS (211 tests at v0.6.2); scientific exit pending (normality, near review, held-out forecast metrics and validation calibration) | Persistence/ridge/learned prediction comparison and calibrated score interface |
| M5 — Transfer and robustness | v0.7.0–v0.7.1 | v0.7.0 exploratory predictor transfer implemented; target execution and scientific review pending | Controlled sim-to-real comparisons, ablations and failure analysis |
| M6 — Independent QA and resource evaluation | v0.8.0–v0.8.1 | Planned | Locked evaluation, group-aware uncertainty, reproducible score replay and measured resource profile |
| M7 — Integrated research release | v0.9.0–v1.0.0 | Planned | Offline demo, reproducible bundle, complete evidence and limitations |

## M0 — Execution foundation

Observed: Docker CPU smoke and short synthetic/Walking Tours workshop runs reported PASS; five initial tests reported PASS. Upstream commit locked. This supports CPU execution only; no MPS or model-quality claim. Native MPS validation is required before reporting MPS results, not a blocker for CPU research.

## M1 — Data and temporal foundation

Observed: S01/R01 subset profiling reported 24,438 verified files, 24,402 frames, 150 sequences. Original strict annotation gate failed; 36 per-sequence NPY files subsequently identified. Corrected strict parser PASS, train-only dynamics PASS and sampling comparison PASS reported on 2026-12-14; no policy selected. Semantic alignment and separate acquisition evidence remain pending.

Exit checks:
- Record acquisition provenance and integrity evidence, dataset use conditions, and updated strict annotation gate. Independently check within-video label alignment/semantics before downstream anomaly evaluation.
- Run v0.2.2 and record per-device candidate fractions, period distributions, abstention reasons and actual processed counts.
- Run v0.2.3 comparison on 16 settings, report eligible windows, temporal information proxies and cost Pareto candidates. Record sampling policy or explicit no-selection decision if evidence is insufficient.
- Keep FPS unknown if not verified. Do not require periodicity to exist merely to pass execution; if periodic evidence is weak, use a conservative documented sampling baseline and test alternatives.

## M2 — Dataset and experiment contract

Observed v0.3.2: 90 tests PASS, experiment registration PASS and independent verification PASS (data_replay=true). Tracking execution milestone complete. M2 scientific leakage review remains open; model comparison not approved.

Observed v0.3.1.1: 80 tests PASS; derived exact gate PASS, 2 videos / 252 frames quarantined, 0 retained cross-partition hashes, fit-only revalidation completed. Original strict FAIL preserved. Near review and experiment tracking remain pending; model comparison not approved.

Observed v0.3.1 (2026-12-14): 73 tests PASS; real-data gate FAIL due to 50 cross-partition file hashes. Candidate split met per-device targets but lock publication and fit revalidation were blocked. Perceptual review pending (424/2,093 pairs flagged). M2 remains incomplete.

Observed v0.3.0 (2026-12-14): 62 pytest tests PASS, real-data loader gate PASS, 84,350 metadata windows verified, all 10 policies matched v0.2.3 and deterministic sampled pixel replay. No test images decoded. Grouped split, independent leakage QA and experiment tracking remain pending; M2 is not complete.

Require sequence boundary, deterministic sampling and invalid-index tests; group-level train/validation split and official test isolation; exact duplicate checks and near-duplicate risk review; recorded earlier exploratory exposure; split/config/run digests and reproducible artifact retrieval. No model comparison with unresolved leakage.

## M3 — Representation and non-predictive controls

Observed v0.4.0: 99 tests PASS, real upstream Encoder smoke PASS, 32 distinct fit videos, zero first-batch checkpoint replay error. Readout effective rank 1.1745; strong pooled covariance concentration. Independent artifact verification PASS twice; near-duplicate review pending; no comparative approval.

Require reproducible motion and random-feature baselines; normal-only training with locked upstream architecture; held-out numerical, variance, covariance and temporal sensitivity diagnostics. Log compute and seeds. If collapse or non-useful representations are observed, investigate and report before increasing capacity. Representation training PASS does not imply H3 is supported.

## M4 — Latent prediction

Require target/context indexing and causal-boundary tests, persistence and ridge baselines, learned predictor under identical horizon/support, and normal-validation forecast metrics. Freeze score normalization and threshold on allowed data only. If a learned predictor offers no meaningful advantage, retain simpler baseline and record the negative finding. Test anomaly claims wait for the locked evaluation milestone.

## M5 — Transfer and robustness

Require synthetic-only, real-only and synthetic-to-real protocols with matched real data budget and transparent compute, declared seeds, robustness cases and failure/abstention analysis. Transfer may be negative; document result rather than requiring improvement as an engineering gate. More devices or Phys-AD require separate data-rights and comparability checks.

## M6 — Independent QA and resources

Freeze evaluation protocol, model identities, splits, score direction, support, metrics, event rules and threshold before opening test scores. Require independent score/label joins, synthetic metric fixtures, common-support baselines, per-device prevalence and performance, sequence-grouped uncertainty and auditable failures. Keep evaluation code separate from model fitting; no test-to-train feedback. CPU measurements report hardware and scope; MPS results require native MPS validation. If a hypothesis is not supported, report it explicitly, not as an execution failure.

## M7 — Research release

Require documented end-to-end replay on authorized data, stable CLI and configs, offline visualization of sequence scores/thresholds/failures, reproducibility report, architecture, hypotheses and limitations. A release may contain a scientifically negative outcome if experiments are valid and honest. No industrial safety certification, real-time SLA, action-conditioned world-model claim or commercial clearance is implied. Do not redistribute restricted datasets/checkpoints.

## Decision record

At each milestone append a dated log entry with version, run IDs, evidence links, pass/fail/inconclusive status for each relevant gate or hypothesis, limitations, and next decision (continue, revise, retain simpler baseline, or stop). Numerical performance targets and timelines are not fixed until a valid baseline and resource measurements are available. See [development rules](DEVELOPMENT_RULES.md).

- v0.6.0: causal latent dynamics baseline implemented, 188 tests, causal prediction and artifact verification PASS; scientific QA pending. Fit-only exploratory prediction; no held-out approval.

- v0.6.1: lightweight nonlinear predictor and context controls implemented; 199 tests, nine-condition execution, parent replay and standalone verification PASS; scientific QA pending. Fit-only; no held-out approval.

- v0.6.2: nested fit-only predictive residual diagnostics implemented; 211 tests, nested residual execution, parent replay and standalone verification PASS; scientific QA pending. No calibrated threshold or anomaly decision.

- v0.6.2.1: read-only review support implemented; actual packet generation, standalone verification and human review pending. No scientific exit approval.

- v0.6.2.1 observed: 230 tests PASS; 490 review sheets generated in 38.30 s, execution PASS; PDF descriptive audit recorded. Standalone verification and scientific review pending.

- v0.6.2.1 standalone verification PASS (run `20261214T132552294059Z_ipad-data-review-verify`); engineering scope complete, scientific review pending.

- v0.6.2.2: extended temporal review implementation; target execution, independent verification and human adjudication pending. No M4 scientific exit approval.

- v0.6.2.2 observed: 244 tests and 458-pair temporal review execution PASS; 4,580 displayed anchor rows analyzed. Standalone verification and scientific review pending.

- v0.6.2.2 final engineering gate PASS: 244 tests, 458 pairs, 17,644 frames, 103.1823 s; standalone verification PASS (`20261214T134720068235Z_ipad-temporal-review-verify`). Scientific review/calibration remain pending; exploratory v0.7.0 may proceed without scientific exit approval.

- v0.7.0: fixed-budget frozen-latent predictor transfer plus real-exposure control implemented; no encoder adaptation or scientific exit approval. See version log.

- v0.7.0: 259 tests, execution and standalone verification PASS; H5 pending.
- v0.7.1: sample efficiency and one-factor robustness implemented; target execution and scientific review pending.

- v0.7.1 observed: 274 tests PASS; nine-condition, 20-config execution PASS, 11,520 forecast rows; parent and full-budget replay PASS. Full report, pin and standalone verification pending; scientific exit pending.

- v0.7.1 final engineering exit: 274 tests, 192.05 s experiment, 11,520 forecast rows, parent/full-budget replay and standalone verification PASS; H5 low-data advantage not supported overall; scientific gate pending. See v0.7.1 log for pin and measured analysis.

- v0.8.0: independent evaluator engineering implementation; target execution pending. Official test remains locked pending scientific protocol, data review and authorization.

- v0.8.0 engineering fit-only exit: 291 tests, independent audit (4.976 s, 180 summaries, 69,120 errors) and standalone verification PASS. Scientific evaluation and locked-test authorization remain pending; next engineering phase v0.8.1.

- v0.8.1 resource and portability implementation; target execution pending, optional native MPS separately verified; scientific test remains locked.

- v0.8.1 Docker CPU engineering exit: 302 tests, 11.492 s resource run, sealed transfer replay, CPU float32 parity, QA summary replay and standalone verification PASS; native MPS unverified, scientific gate locked. Next CPU-scope engineering phase v0.9.0.

- v0.9.0 integrated offline research dashboard implementation; target execution, artifact verification and browser visual check pending; scientific test remains locked.

- v0.9.0: 319 tests, demo generation and standalone artifact verification PASS; initial browser-rendered PDF observed. Interactive selector/button smoke check unreported, scientific test locked; release preparation next.

- v1.0.0 local release packet implementation: source snapshot, aggregate evidence, reproducibility and limitations; target generation and standalone verification pending. No scientific, MPS, full browser-interaction or redistribution clearance.

- v1.0.0 final CPU engineering exit (2026-12-15 JST): 338 tests PASS (34.49 s), release generation PASS (6.150 s), 111 source files / 381092 ZIP bytes, 180 aggregate rows and standalone verification PASS. See version log for record pins. Scientific evaluation, native MPS, full browser interaction, clean-room reproduction and rights clearance remain pending. Historical archive retained at its original source commit.
