# Industrial World Model QA — research release v1.0.0

## Status and contribution

Non-commercial exploratory research harness for lightweight visual representation learning, causal latent forecasting, predictive residual diagnostics and independent evaluation. This is a software/research release, not a validated industrial anomaly detector, action-conditioned simulator, safety system or production service. CPU engineering evidence through v1.0.0 is observed; release-packet generation and standalone verification PASS. No new dataset, weights or externally certified rights are supplied.

## Implemented architecture

```mermaid
flowchart LR
    A[IPAD manifest and group split] --> B[Temporal sampling and clips]
    B --> C[Frozen random ViT / LeVJEPA / DINOv2]
    C --> D[Causal latent arrays]
    D --> E[Baseline / ridge / transfer predictors]
    E --> F[Sealed residual and error tables]
    F --> G[Independent score audit]
    G --> H[CPU resource benchmark]
    G --> I[Offline evidence dashboard]
    H --> I
    I --> J[Local release packet]
    K[Locked scientific test] -. blocked .-> G
```

IPAD initial profile: 150 sequences, 24,402 frames, 114 official train and 36 official test. Original strict split FAIL (50 exact cross-partition hashes); derived quarantine removed 2 videos / 252 frames, yielding 89 fit sequences / 13,993 frames and 23 validation / 3,651 frames. Test remains 36 sequences / 6,506 frames, unchanged. Test hashes informed sanitation; earlier structural/label inspection and all-official-train exploratory exposure are disclosed. Near review has 458 candidate pairs, not 458 confirmed duplicates. Normality not verified. The matched predictive cohort has 32 unique fit clips (16 per domain), one origin per clip, four observations and four future latent targets. All representation conditions retain encoder exposure limitations. R01-only transfer evaluation uses 16 query videos, same-device video exclusion for predictor fitting. No independent end-to-end held-out performance.

The encoder uses the pinned MLO-lab LeVJEPA workshop recipe (see upstream.lock.json), with matched random and framewise DINOv2 controls. Representation diagnostics include covariance, effective rank, domain concentration, SIGReg weight and view/token ablation. Causal prefixes independently re-extracted in v0.6.0. Distinguish frame-index horizon from elapsed time; FPS not verified.

For the v0.7.0–0.7.1 direction-only transfer predictor, concatenate three observed latent differences into u, then use x=[u/||u||,1], with zero direction for zero norm. Targets are four future displacements from the final observation. Full-batch dual update with K=XX^T, zero C initialization, step size .2, regularization .01:

```math
C\leftarrow (1-\eta\lambda)C,\qquad
C_{I}\leftarrow C_{I}-\frac{\eta}{|I|}(K_{I}C_{old}-Y_I).
```

The residual uses pre-decay C_old. Prediction q X^T C, scaled squared error by mean observed adjacent motion squared norm of the other real fold videos. Evaluation scale is not a fitted predictor input; low-k analysis uses full other-real context for scoring and is not restricted-data deployment calibration. Four transfer schedules compare synthetic-only, real-only, 32 synthetic + 32 real updates, and 32 real updates; real-half matches real exposure, real-only matches total updates, not total presentations at k<15. See [v0.7.1](logs/v0.7.1.md). Earlier ridge/PCA/RBF and nested MAD/rank diagnostics retain their own contracts.

## Hypotheses and evidence

| Hypothesis | Observed result | Status |
|---|---|---|
| H1 recurring motion | R01 0/34 accepted, S01 49/80, mainly period 4; search-bound/acquisition confounds | Exploratory, not calibrated or physical periodicity proof |
| H2 sampling trade-off | 8/1 dominates workshop 8/2 on active proxies at equal sparse attention proxy; no policy selected | Proxy evidence only; no held-out benefit |
| H3 trained representation utility | Strong device concentration (v0.5.0 trained readout between trace fraction .99952); all trained arms lower motion rho than random ViT on both devices in v0.5.1 | Not confirmed; no causal attribution or collapse verdict |
| H4 latent prediction and anomaly detection | Ridge beats persistence in 64/72 within-representation/device/horizon cells; RBF rank-4 never beats full ridge in those cells; mean displacement competitive on R01 | Exploratory forecast benefit, no anomaly endpoint |
| H5 synthetic transfer | Small mixed gains, no overall low-data advantage; DINOv2 relative gain fails to beat persistence | Not supported overall for tested frozen predictors |
| H6 resource/quality trade-off | CPU prepared prediction and audit fast; float32 parity PASS | Partial resource evidence only, not end-to-end or accuracy/resource optimum |

Primary evidence: [v0.2.2](logs/v0.2.2.md), [v0.2.3](logs/v0.2.3.md), [v0.5.0](logs/v0.5.0.md), [v0.5.1](logs/v0.5.1.md), [v0.6.0](logs/v0.6.0.md), [v0.6.1](logs/v0.6.1.md), [v0.7.1](logs/v0.7.1.md), [v0.8.0](logs/v0.8.0.md), [v0.8.1](logs/v0.8.1.md).

## Negative results and controlled observations

- Random ViT had lowest ridge/persistence ratio in all eight device/horizon comparisons across conditions in v0.6.0; this is not proof of physical-state accuracy or superiority on anomaly tasks. DINOv2 framewise persistence is stronger than fitted methods in these tests. Trained encoders have fit exposure; geometries are not equivalent.
- v0.6.1 tested Gaussian RBF with a rank-4 bottleneck and fixed regularization; no cell improves on full ridge. Not a general rejection of nonlinear dynamics.
- v0.7.1 unweighted mean of per-representation subset-median transfer gain vs real-only at k=3/7/15: approximately +0.0141%, +0.0704%, +0.0324%. Gains vs real-half approximately +0.1084%, +0.1892%, +0.1751%. No consistent low-data advantage overall. These are descriptive condition averages, not IID samples or pooled effect estimates.
- v0.7.1 at k=7 seed=17 context direction beats intercept-only in all nine representations; magnitude map increases error in eight of nine, scale-dependent and saturating. 30% query-difference perturbation increases reference-relative error in eight of nine, mean about 0.223%; limited context dependence is an alternative explanation to robustness.
- v0.8.0 paired 2,000-video resampling (seed 802): gain vs real-only ranges include zero in 8/9 at k=7 and 7/9 at k=15. DINOv2 positive in both, random ViT negative throughout at k=15. These are descriptive percentiles of fixed overlapping fit folds, not confidence intervals from independent data. DINOv2 transfer/persistence ratio 1.1000 at k=7, 1.0603 at k=15; relative improvement does not imply beating persistence.
- No winner, threshold or scientific validation. No physical-state, anomaly AUROC/AUPRC, detection delay or real event performance claimed.

## Engineering evidence

| Version | Recorded execution |
|---|---|
| v0.7.1 | 274 tests, 192.05 s transfer robustness, 9 conditions × 20 configs × 16 queries × 4 horizons = 11,520 rows, standalone PASS |
| v0.8.0 | 291 tests, 4.976 s independent audit, 69,120 method errors; artificial frame/event fixture PASS; standalone PASS |
| v0.8.1 | 302 tests, 11.492 s resource run, CPU float32 parity and standalone PASS |
| v0.9.0 | 319 tests, demo generation and deterministic verification PASS; initial browser rendering observed |
| v1.0.0 | 338 tests, 6.150 s release generation, 111-file source archive, aggregate replay and standalone verification PASS |

Mac Studio M1 Docker CPU: prepared Torch float32 resident median B1 .04990–.05873 ms and B16 .62396–.84483 ms, with 16 distinct fold predictors; excludes image decode, encoder and coefficient setup. QA score audit 155.016 ms median / 74,315.1 rows/s (excludes provenance, parsing, bootstrap and writes); cumulative process high-water RSS 293.74 MiB. MPS unavailable in Docker, native MPS unverified. Thirty repetitions do not establish a tail SLA. See [resource log](logs/v0.8.1.md).

## Research limitations and next work

Separate engineering integrity from scientific validation. Review near-duplicate and normality evidence, confirm label semantics and alignment and rights, freeze the scorer and independent evaluation protocol, use approved calibration data, then authorize locked test separately. Avoid reuse of previously explored data as untouched holdout. Future work: temporal context and scale calibration, encoder-level transfer, independent cohorts, causal per-frame score coverage and event metrics, end-to-end latency and native MPS. Full interactive browser selector/button smoke check not yet reported; initial static browser rendering is observed.

## Use and distribution

Repository has no general-purpose license grant established here. Do not infer commercial or redistribution permission from public visibility or research intent. Data, model weights, checkpoints, derived contact sheets and raw scores remain local; third-party code/models/data subject to their own terms. Release packet is local by default; source archive includes selected tracked text/code and version logs; aggregate evidence may still require rights review. No certification of redistribution rights, safety, compliance or production readiness. See [reproducibility](REPRODUCIBILITY.md).

## Final engineering closeout — 2026-12-15 JST

The local release packet and independent verifier passed on the target Docker CPU environment. The archived source commit is `a4b6463112876e345b059f77f68ad54c6bb9e7ac`; see [v1.0.0 log](logs/v1.0.0.md) for source and release pins. This documentation update is retrospective and does not regenerate the historical archive. Scientific validation remains pending.
