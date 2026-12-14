# Target architecture — Industrial World Model QA

Status: historical proposed architecture (v0.2.2 baseline), with observed v1.0.0 implementation mapping below. This is an offline research system, not a deployed industrial control or safety system.

## Logical data flow

```mermaid
flowchart TD
    A[Authorized video data] --> B[Acquisition and provenance]
    B --> C[Structural and label QA]
    C --> D[Group split and frozen manifest]
    D --> E[Train-only temporal analysis and sampling]
    E --> F[Sequence-aware clips]
    F --> G[Shared LeVJEPA encoder]
    G --> H[Latent representations]
    H --> I[Persistence and linear baselines]
    H --> J[Lightweight latent predictor]
    I --> K[Prediction residual scorer]
    J --> K
    F --> L[Motion and non-predictive baselines]
    L --> M[Independent evaluator]
    K --> M
    D --> N[Held-out labels and split manifest]
    N --> M
    M --> O[Metrics uncertainty and failure analysis]
    O --> P[Offline QA visualization]
    Q[Experiment registry and gates] -.-> B
    Q -.-> F
    Q -.-> J
    Q -.-> M
```

The split manifest governs access to data for fit, validation and test. The evaluation branch applies a frozen sampling policy and model; it does not route test labels or scores back into model training or threshold selection. Exploratory analyses already performed on official training data are documented separately from confirmatory comparisons.

## Components and responsibilities

| Layer | Responsibility | Planned interface | Current state |
|---|---|---|---|
| Acquisition | Revision, file manifest, usage note, hashes | Dataset subset + provenance | Implemented |
| Structural QA | Video IDs, frame order, decode, label structure | Profile + gate JSON | Implemented; strict rerun pending |
| Temporal analysis | Motion signal, ACF/FFT candidates | Per-sequence signals and report | Implemented; real-data run pending |
| Sampling | Feasible clip policies, coverage and resource proxies | Versioned sampling policy | Next |
| Dataset | Video-isolated clips, split enforcement, deterministic sampler | Clip tensor + metadata | Planned |
| Representation | Locked upstream encoder/projector/SIGReg | Readout and patch features | v0.4.0 frozen random extraction and artifact verification PASS; v0.4.0.1 read-only covariance decomposition and artifact verification PASS |
| Dynamics | Causal latent forecasting, simple and learned predictors | Forecast + validity metadata | Planned |
| Scoring | Residual, calibration and abstention | Frame-indexed scores and thresholds | Planned |
| Independent QA | Frozen evaluation, metrics, uncertainty and negative controls | Score/label join and evidence report | Planned |
| Research UI | Inspect timelines and representative failures | Offline HTML or lightweight local UI | Proposed, technology undecided |
| Experiment record | Configs, hashes, seeds, environment and decisions | Pinned local record + source inventories + verification | v0.3.2 execution PASS; model-specific extension pending |

## Mathematical interfaces

For a sequence with frame indices, a clip is a causal observation ending at index t. With clip length L and stride s:

```math
C_t=(I_{t-(L-1)s},\ldots,I_{t-s},I_t),\qquad z_t=E_\theta(C_t).
```

The first predictive experiment freezes the representation encoder and fits a lightweight predictor on normal train sequences. For horizon h in original frame intervals and a history of m readouts:

```math
\widehat z_{t+h}=g_\psi(z_t,z_{t-\delta},\ldots,z_{t-(m-1)\delta}).
```

A persistence predictor uses the most recent readout; a linear/ridge predictor is a mandatory comparator. A small MLP or causal temporal model is a candidate, not a selected architecture. Fit target/context construction only on legal windows in the same sequence. Explicitly distinguish observation stride s, embedding hop delta and horizon h. For initial tests, avoid context-target raw-frame overlap (h at least the target clip span in frame intervals plus one) or report overlap as a separate controlled experiment. Forecasts must use no images after t; the forecast error becomes available only when the target clip ending at t+h is observed.

A candidate scoring rule is normalized squared error in a frozen latent feature space:

```math
r_{t+h}=\frac{1}{D}\|z_{t+h}-\widehat z_{t+h}\|_2^2.
```

Compare to motion-energy and non-predictive latent-distance baselines. The residual is not an anomaly probability. Any feature normalization, covariance regularization, thresholds or score fusion must be fitted on train/validation only and tested independently. No action-conditioned transition, causal intervention or counterfactual simulator is assumed: IPAD is observational video. The proposed world-model claim is restricted to learned predictive visual dynamics if supported by evidence.

## Interfaces and invariants

- Clip metadata: dataset revision/manifest digest, device, sequence, split, original frame indices, preprocessing version and input tensor layout. No cross-sequence padding or silent boundary crossing.
- v0.4.1 baseline artifact: clip identity, feature matrix, method, reference mode, query-video exclusion, reference count, score or abstention, source record and pixel digest. Actual fit-only run PASS (192 scores, exact pixel replay); 114 tests PASS, artifact verification PASS twice; no comparative approval.
- v0.4.2 pretrained control: pinned DINOv2 ViT-S/14 weights and config, exact fit pixel replay, frame CLS, temporal mean, covariance and shared score contract. Actual run and artifact verification PASS; no held-out evaluation.
- v0.5.0 training: fixed verified fit cohort, device-balanced shuffled batches, locked upstream recipe, AdamW, encoder/projector/optimizer/RNG checkpoint, fit diagnostics and sealed parent chain. 129 tests, fit training and artifact verification PASS; domain concentration warning; scientific QA pending; assumed normality only.
- v0.5.0.1 concentration: read-only matched sealed features, optional initial projector reconstruction, covariance ratios, CKA and scale-normalized reversal; 138 tests, concentration diagnostics and artifact verification PASS; scientific QA pending.
- v0.5.0.2 weight ablation: four independently initialized matched arms, strict baseline state and feature replay, RNG boundary checks, per-arm checkpoints and sealed diagnostics; 148 tests, four-arm execution and artifact verification PASS.
- v0.5.0.3 ECF diagnostics: four verified frozen checkpoints, eval-mode masked views, common directions and nested balanced subsamples; finite-cohort ECF error and upstream formula verification; no optimization. 158 tests, ECF diagnostics and artifact verification PASS.
- v0.5.0.4 view/token ablation: independent matched arms, fixed lambda and batch, global/local token budget or crop scale change, baseline replay and sealed checkpoints; 168 tests, four-arm execution and artifact verification PASS; scientific QA pending.
- v0.5.1 assessment: read-only matched features from nine conditions; device probe, within-domain CKA, motion proxy association, within-clip lag geometry and sealed parent chain; 178 tests and nine-condition assessment PASS; separate artifact verification status pending. No physical-state labels or held-out approval.
- v0.6.0 prediction: frozen nine-condition encoders, independently re-extracted causal prefixes, per-device video-excluded direct ridge and nonlearned controls, fold-local normalization, sealed per-video errors; 188 tests, causal prediction and artifact verification PASS; scientific QA pending.
- v0.6.1 lightweight predictor: sealed causal arrays reused, train-fold-only PCA (rank cap 4), mean displacement, matched linear and centered Gaussian kernel ridge, shifted training targets, paired errors and baseline replay; 199 tests, nine-condition execution, parent replay and standalone verification PASS; scientific QA pending.
- Representation artifact: encoder checkpoint digest, upstream commit, feature dimension, readout/patch selection and inference configuration.
- Prediction artifact: target frame index, history indices, horizon, predictor ID, residual, valid/invalid status and reason. Warm-up or unscored frames remain missing, not normal.
- Evaluation: join on exact dataset/device/sequence/frame identity; preserve original label convention and score direction. Compare models on common eligible frames and record coverage. Use separately versioned evaluator and immutable label/split manifests.
- No network inference API or external LLM required. CPU reference and native MPS acceleration are separate execution environments; Docker has no direct MPS path.
- Artifacts remain local by default. Report summaries and reproducible configuration in Git. Do not distribute restricted data, model weights or sensitive raw media.

## Final deliverable

Target: a reproducible offline workflow from authorized data to independently checked temporal predictions and anomaly scores, with baseline comparisons and inspectable examples of failures. Independent QA means scoring/evaluation is logically isolated from fitting and calibration, not third-party certification. Production monitoring, realtime control, deployment SLAs, safety guarantees and commercial use are out of scope.

- v0.6.2: nested outer/inner video exclusion, three residual methods, median/MAD and empirical rank normalization, equal-horizon aggregation and method agreement. No held-out calibration.

## v1.0.0 observed implementation mapping

See [release findings](RESEARCH_RELEASE.md) for the implemented pipeline, algorithm and boundaries. Data acquisition, structural QA, sampling and group-aware loaders are implemented; original strict exact-overlap gate failed and derived quarantine gate passed, human near-review remains pending. Frozen representation and predictor experiments, nested residual diagnostics, transfer and robustness, independent fit-only score audit, CPU resource evaluation and offline evidence dashboard executed successfully. Real frame/event anomaly scoring, threshold calibration, independent held-out evaluation and production inference are not implemented as validated workflows. The release packet snapshots source and aggregate results; it does not train or distribute weights or data.
