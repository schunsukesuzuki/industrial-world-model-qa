# Research hypotheses and experimental protocol

Status: proposed, not confirmed. Hypotheses are falsifiable comparisons; implementation execution and research outcomes are separate. No target performance is assumed from the workshop run.

## Questions and hypotheses

| ID | Hypothesis / expected direction | Primary comparison | Evidence against |
|---|---|---|---|
| H1 | Normal industrial sequences contain detectable recurring motion structure | Train-only motion ACF/FFT versus temporally shuffled controls; known-period synthetic controls | Candidate rates/period recovery indistinguishable from controls, or unstable under reasonable perturbation |
| H2 | Data-informed clip/stride policies retain useful temporal structure at lower cost than naive settings | 16 candidate policies versus workshop 8/2 and dense stride-1 references under comparable span or token budget | No favorable cost/retention trade-off or no downstream held-out benefit |
| H3 | Normal-data LeVJEPA learning improves representation utility without pathological collapse | Trained encoder versus fixed random encoder with matched data/scoring; SIGReg ablation | No improvement on held-out diagnostics or baseline score, or low-rank/constant representation |
| H4 | Explicit latent prediction improves detection of abnormal dynamics beyond persistence and non-predictive scoring | Learned predictor versus persistence, ridge and non-predictive motion/feature baselines at fixed horizon | No lower normal-validation forecast error and no improvement in held-out anomaly ranking |
| H5 | Synthetic pretraining followed by real adaptation improves real-device data efficiency | Real-only versus synthetic-only versus synthetic-to-real using matched real data and controlled compute | No gain in real-domain performance or negative transfer |
| H6 | Lightweight settings offer a useful accuracy/resource trade-off on the target hardware | Frozen comparable pipelines, measured latency/memory/throughput versus model quality | Apparent quality gain depends on unbounded resource increase, or resource saving destroys performance |

H1 is exploratory in v0.2.2; its ACF/FFT agreement heuristic alone is not a calibrated significance test. H2–H6 were planned at the initial baseline; see the v1.0.0 findings matrix for observed outcomes. Expected directions are hypotheses, not acceptance guarantees.

## Data and split policy

Start with IPAD S01 synthetic and R01 real. Prior profiling reported 114 official train videos (17,896 frames) and 36 official test videos (6,506 frames), 150 total. Updated strict annotation gate, semantic alignment and real-data temporal diagnostics remain pending in the supplied logs.

- The official test set is held for locked evaluation. Earlier structural inspection and label inventory are disclosed; no test scores have been supplied.
- Establish a deterministic video-grouped train/validation partition before model fitting, recording device, source and group identity, seed, counts and digest. Do not split overlapping clips from the same video across fit and validation. Audit exact duplicates and investigate near-duplicates/source overlap before finalizing.
- Because v0.2.2 explores all official train videos, the future validation split is not untouched for that exploration. Rerun selection inside the fit subset for confirmatory comparisons or use a separate unseen cohort; disclose any exposure.
- Use normal training data for representation/predictor learning. Use validation normal data for threshold calibration (e.g., a predeclared upper quantile); if labeled anomalies in a valid separate validation set are available, supervised tuning is a separately reported protocol. Do not select threshold on the official test set.
- Compare S01/R01 per device, not solely by pooled frames. Their domain differences include possible scene and machine differences; transfer benefits cannot be attributed solely to synthetic realism.
- Verify data use rights separately; external validation on Phys-AD is optional and not yet authorized/implemented in this plan.

## Experimental design

### Sampling (H1–H2)

For a clip of L sampled frames and stride s, source span and candidate-period coverage are

```math
S=(L-1)s+1,\qquad c(T)=\frac{(L-1)s}{T}.
```

For a sequence of N frames, eligible unpadded start count is

```math
A(N,L,s)=\max(0,N-S+1).
```

Coverage is not a guarantee of information retention. A sinusoidal component of period T needs sampling frequency greater than twice its frequency for unambiguous sampling (s < T/2 for that component); non-sinusoidal harmonics can alias earlier. Use full-resolution motion signal as a proxy reference, compare on aligned support, and specify interpolation/reconstruction and phase handling in v0.2.3. Report coverage, retention proxy, aliasing diagnostics, abstention and estimated costs separately. Candidate grid: L in {4,8,16,32}; s in {1,2,4,8}. Do not conflate a cost proxy with measured wall time.

### Representation and prediction (H3–H4)

Use the locked upstream LeVJEPA-Tiny architecture and multi-view objective from [v0.1.1](logs/v0.1.1.md). Assess finite outputs, held-out invariance, per-dimension variance, covariance eigenspectrum and effective rank on a sufficiently sized embedding collection. For nonnegative covariance eigenvalues lambda and positive trace, one possible effective-rank diagnostic is

```math
p_i=\frac{\lambda_i}{\sum_j\lambda_j},\qquad
r_{\mathrm{eff}}=\exp\left(-\sum_{i:p_i>0}p_i\log p_i\right).
```

Report sample count and rank bound; zero trace is a degenerate case, not a meaningful full-rank result. Use frozen encoder features initially to isolate predictor contribution. Compare persistence, ridge, and a small learned predictor under the same input history, targets and horizon. Forecast error on held-out normal sequences and anomaly ranking are distinct endpoints. No causal intervention or action prediction is claimed.

### Transfer, robustness and resources (H5–H6)

For transfer, match the amount of real training data, real adaptation budget, split and evaluation; report synthetic pretraining cost separately and include a total-compute-matched comparison where feasible. Start with frozen encoder/linear adaptation, then consider LoRA only if justified. Investigate temporal stride, prediction horizon, SIGReg, camera/illumination perturbations and missing-frame handling with one controlled axis at a time. Measure CPU and native MPS (after its smoke gate), including warm-up, repetitions, synchronization, image decode scope, peak memory measurement method and failure modes.

## Endpoints and statistical evidence

| Endpoint | Planned measure |
|---|---|
| Periodicity | Candidate/abstention rates; known-period recovery error on fixtures; period stability and shuffled controls |
| Sampling | Eligible-window/sequence coverage; temporal signal retention proxy; token counts, attention proxy and measured cost later |
| Representation | Held-out invariance, variance, effective rank and covariance spectrum |
| Forecasting | Held-out normal latent MSE at declared horizons; persistence/ridge comparison |
| Anomaly ranking | Frame AUROC and AUPRC with prevalence, per-device and common score support |
| Operational threshold | Precision, recall, false alarms per scored frame or sequence; event-level recall/false alarms under predeclared event definition |
| Detection delay | Frame intervals from annotated event onset to first eligible alarm; censored misses reported |
| Compute | End-to-end and model-only latency, throughput, peak memory, hardware/backend and measured scope |

No seconds-based delay or false alarms/hour without verified FPS. Frame labels are temporally correlated: bootstrap by sequence within device (not independent frames), or use another declared group-aware procedure. Use paired comparisons on identical eligible examples, report per-seed results (proposed initial seeds 0, 1, 2 for substantive model comparisons), point estimates, uncertainty and missing scores. A one-class split may make AUROC undefined; report null, not a fabricated score. For event metrics freeze merging/matching, threshold, and alarm persistence rules before test. Report all misses and excluded/warm-up frames.

Before confirmatory test, register a primary metric per hypothesis, baseline, direction, practical effect threshold, budget, seeds, split and analysis rule in the version log. Thresholds and minimum useful effects are not yet empirically justified; set them using train/validation evidence and stakeholder requirements before unblinding test scores, rather than inventing target AUROC. Exploratory results may motivate a new experiment but not retrospective success criteria. Report adverse and inconclusive outcomes.

### H5 exploratory screening decision — v0.7.0

The initial transfer comparison uses frozen causal latent arrays and a small displacement predictor only. Match total updates for three primary arms and real-update exposure for a fourth control. Fit-video exclusion is not end-to-end holdout; encoder transfer and distinct real-video sample efficiency remain separate unanswered questions. No scientific validation or threshold approval is implied. See [v0.7.0 protocol](logs/v0.7.0.md).

H5 v0.7.1: 9-condition unweighted mean median gains vs real-only at k=3/7/15 are +.0141/+.0704/+.0324 percent (respectively); no consistent low-data transfer advantage overall. Some representation-specific small gains, descriptive only. Context direction outperforms intercept-only in all nine at k=7 seed=17; not evidence of synthetic transfer alone. Engineering verification PASS; independent scientific evaluation pending.

## v1.0.0 synthesis

[Research release findings](RESEARCH_RELEASE.md) maps H1–H6 to the observed evidence, including adverse and inconclusive results. No hypothesis has been confirmed by an independent locked-test study. Engineering replay does not constitute scientific acceptance.
