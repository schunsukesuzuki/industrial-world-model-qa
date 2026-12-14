# Industrial World Model QA — v1.0.0

A non-commercial research harness for lightweight video representation learning and independent QA. Current version v1.0.0 adds a local research release packet: source archive, digest manifest, aggregate evidence and independently replayable verification. 338 tests, release-packet generation and standalone verification PASS (Docker CPU). v0.9.0 demo generation and standalone verification PASS; initial browser rendering observed, full interaction check unreported. v0.8.0 target execution and standalone verification PASS; v0.8.1 Docker CPU execution and standalone verification PASS; native MPS unverified. Official test remains locked and scientific validation is pending. No external data or anomaly benchmark is bundled.

## Research plan and architecture

See the [research documentation index](docs/README.md) for the [roadmap](docs/ROADMAP.md), [target architecture](docs/ARCHITECTURE.md), [research hypotheses](docs/RESEARCH_HYPOTHESES.md), [common development rules](docs/DEVELOPMENT_RULES.md) and [milestones](docs/MILESTONES.md). The documents distinguish the proposed final system from observed implementation and execution evidence. The [versioned development logs](docs/logs/README.md) remain the record of actual experiments.

## Quick start — Apple Silicon / Docker Desktop

From the extracted repository directory:

```bash
# Optional: create .env with LAB_PORT=8888 and CPU_THREADS=4 if needed
docker compose up -d --build
docker compose ps
docker compose logs lab
```

JupyterLab is accessible on `http://127.0.0.1:8888` with the token printed in the logs. The port is bound to loopback only. Docker Desktop: allocate about 8 CPU cores and 16–24 GB RAM as a starting point (not required or measured). No Rosetta, NVIDIA runtime, or distributed setup is needed. If port 8888 is occupied, change `LAB_PORT` in `.env`.

### v0.1.0 — environment gate (CPU)

```bash
docker compose exec -T lab python -m pytest -q
docker compose exec -T lab python -m industrial_qa smoke --device cpu
```

### v0.1.1 — official model components, synthetic integration smoke

```bash
docker compose exec -T lab python -m industrial_qa fetch-upstream
docker compose exec -T lab python -m industrial_qa workshop --device cpu --source synthetic --steps 5 --batch-size 4
```

`fetch-upstream` clones the official repository into `vendor/LeVJEPA`, checks the expected layout and records the exact commit in `upstream.lock.json`. The initial checkout follows main unless `--ref <full-commit-sha>` is passed. Commit the generated lock file to your own repository for repeatability; the vendor directory is ignored. Subsequent runs reject a different HEAD or tracked modifications. Internet access is required on first setup. If upstream layout changes, the fetch or import deliberately fails rather than silently substituting a different architecture.

The synthetic run uses a generated moving square, not Walking Tours, and is strictly an integration test.

### v0.1.1 — real workshop data (CPU)

Review the original dataset and video usage conditions before download/use. The authors publish a decoded frame cache (~300 MB) for their workshop. No video or dataset is bundled here.

```bash
docker compose exec -T lab python -m industrial_qa workshop --device cpu --source walking-tours --steps 5 --batch-size 4
```

The first real-data run resolves the dataset commit via Hugging Face, downloads `workshop_frames.pt` and logs the revision and SHA-256. To repeat the same data, use `--dataset-revision <recorded-sha>`. Alternatively place a trusted NCHW uint8 tensor file in `data/` and specify `--frames data/workshop_frames.pt`; its SHA-256 is recorded, but the user is responsible for its provenance. `torch.load(..., weights_only=True)` is used.


## v0.2.0 / v0.2.1 — IPAD data acquisition and profiling

Review the [original project](https://ljf1113.github.io/IPAD_VAD/) and obtain or confirm permission for your intended use before acquiring the dataset. The [HF mirror](https://huggingface.co/datasets/MSherbinii/ipad-industrial-anomaly) is a third-party upload and does not provide an explicit dataset license; the project website's license is not a dataset license. The CLI requires a usage note; this is a provenance record, not a grant of rights. No data or weights should be committed.

The HF mirror stores a single ~8.92 GB ZIP, so the first download is the entire archive; only requested devices are extracted. Leave sufficient free space for both cache and selected uncompressed data. Default selection is S01 and R01 (synthetic/real conveyor). Existing destinations are not overwritten. For an authorized ZIP acquired separately, use --archive and --source-note.

    docker compose exec -T lab python -m pytest -q
    docker compose exec -T lab python -m industrial_qa ipad-fetch --devices S01 R01 --usage-note "REPLACE with actual reviewed permission or terms"
    docker compose exec -T lab python -m industrial_qa ipad-profile --devices S01 R01

The default subset is data/ipad/R01_S01/. Acquisition records the resolved HF revision, full archive SHA-256 and extracted file manifest (size, SHA-256); the profile checks the manifest and all file hashes by default. The archive reader rejects traversal, symlinks, duplicates and excessive extraction sizes. The profile groups frames by device/split/video folder, reads image headers for every frame, and decodes first/middle/last frames by default. Use --decode-all to validate all image decodes. Use --size-only only when explicitly accepting weaker verification.

Outputs under artifacts/<UTC>_ipad-profile/: profile.json, sequences.csv, report.md and gate.json. The actual extracted IPAD mirror contains <device>/test_label/<sequence>.npy (confirmed by maintainer file listing: R01 15, S01 21). v0.2.1.1 introduced per-sequence matching; v0.2.1.2 normalizes whole ASCII decimal IDs by removing leading zeros, rejects collisions on either side, preserves original IDs and checks each vector's shape, binary values and frame count. The corrected strict profile reported PASS on Mac Studio Docker on 2026-12-14 (see [v0.2.1.2 log](docs/logs/v0.2.1.2.md)); semantic alignment remains unverified. Duplicate and extra IDs are rejected, missing IDs are reported, and device-wide frame_labels_<device>.npy remains supported. If both formats are present, corresponding vectors must agree. Label indices are assumed to follow lexicographic frame order; no semantic alignment claim is made. If labels are absent, test normal/anomaly counts are unknown; --require-labels makes missing labels a failed gate. --labels-dir accepts separately acquired authorized NPY labels. Re-profile existing data without downloading again:

    docker compose exec -T lab python -m industrial_qa ipad-profile --devices S01 R01 --decode-all --require-labels
 Unexpected label layouts require inspection rather than guessed labels. Frame files alone do not establish FPS or duration; these remain null. No event/semantic annotation alignment is claimed. A structural PASS does not mean ready for anomaly evaluation or independent train/test leak checks.

The new implementation uses existing dependencies; no Compose rebuild is required for an existing bind-mounted checkout. See [versioned logs](docs/logs/README.md).

## v0.2.2 — Train-only temporal dynamics

No download or Compose rebuild required. Run after structural profiling; the strict annotation gate is separate and remains required for downstream anomaly evaluation.

    docker compose exec -T lab python -m industrial_qa ipad-dynamics --devices S01 R01

All extracted files are SHA-256 checked against the acquisition manifest. Only training images are decoded and analyzed; the test set is not used for sampling decisions. Each sequence is processed independently at stride 1, with consecutive numeric frame indices required. Resize grayscale to 96x96, compute mean absolute adjacent-frame difference on [0,1], remove a linear trend and estimate overlap-normalized autocorrelation and a Hann-windowed FFT. The default candidate lag search is 4–96 frame intervals with at least three cycles of observed motion. ACF peak >= 0.45 and spectral peak power >= 15% of all non-DC power are required, with ACF/FFT agreement within max(2 frames, 20% of lag). These are exploratory heuristic thresholds, not calibrated significance levels. Flat, short and disagreeing signals abstain. Motion energy can have harmonic periods different from the actual machine cycle; no physical period is asserted. FPS is unknown, so all periods are frame intervals. No clip length or stride is selected yet.

Outputs: artifacts/<UTC>_ipad-dynamics/{experiment.json,sequences.csv,signals.jsonl,dynamics.json,report.md,diagnostics.png,period_distribution.png,gate.json}. The diagnostics plot displays the first accepted sequence ID per device (or first sequence if none), not an unbiased representative. Per-device medians and quartiles summarize accepted candidates only. PASS denotes execution integrity, even if all sequences abstain. See [v0.2.2 log](docs/logs/v0.2.2.md).

## v0.2.3 — Train-only temporal sampling design

Compare 16 clip-length/stride combinations using a successful v0.2.2 run. No additional data download or Docker rebuild is required.

    docker compose exec -T lab python -m industrial_qa ipad-dynamics --devices S01 R01
    DYNAMICS=$(ls -dt artifacts/*_ipad-dynamics | head -1)
    docker compose exec -T lab python -m industrial_qa ipad-sampling --devices S01 R01 --dynamics-run "$DYNAMICS" --verify-signals

An existing successful dynamics run can be supplied instead. The explicit run directory is validated against the acquisition manifest, source configuration, sequence inventory and recomputed period diagnostics. Optional --verify-signals re-decodes all training images to confirm motion signals; without it the gate checks historical artifact consistency, not original image-to-signal correspondence.

Outputs include per-policy and per-sequence CSV, coverage and Pareto plots, sampling.json and decision.json. Compare eligible windows, period coverage, common-support scalar motion-energy reconstruction, spectral risk and attention-cost proxies. These are not measured model quality or runtime. Missing objectives are disclosed; no policy is automatically selected. The 8/2 workshop baseline is not an optimum. See [mathematical specification](docs/logs/v0.2.3.md).

## Native macOS MPS — actual GPU training

Docker Desktop runs Linux in a VM. PyTorch MPS requires native macOS. The same code and shared project directory are used; do not expect `--device mps` to work inside Compose. No host service or network bridge is required. JupyterLab can remain running in Compose while training runs on the host.

Use native arm64 Python 3.12 (e.g. the existing environment's interpreter if appropriate; a separate venv is recommended):

```bash
python3.12 -m venv .venv-mps
source .venv-mps/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
export PYTHONPATH="$PWD/src"
export HF_HOME="$PWD/data/hf-cache"
export MPLBACKEND=Agg
unset PYTORCH_ENABLE_MPS_FALLBACK
python -m industrial_qa smoke --device mps
python -m industrial_qa fetch-upstream
python -m industrial_qa workshop --device mps --source synthetic --steps 5 --batch-size 4
python -m industrial_qa workshop --device mps --source walking-tours --steps 20 --batch-size 8
```

The official augmentation module runs on CPU by default on MPS (ROIAlign portability), while encoder/projector/SIGReg/optimizer execute on MPS. This explicit split is recorded. Use `--view-device mps` to test full MPS augmentation separately, with fallback disabled. If an operation is unsupported, inspect the failed gate; no automatic CPU fallback is enabled by this project. Avoid running large CPU and MPS experiments concurrently on unified memory. All suggested step counts/batches are starting points, not timings or guarantees.

After the small real-data runs pass, increase steps gradually. The upstream workshop default is 1000 steps, batch 128; matching the recipe does not imply matching the paper's accuracy or runtime. Smaller batches change SIGReg statistics.

## Model and scope

The runner imports the official `Encoder`, `Projector`, `SIGReg`, `ViewBuilder` directly from a locked upstream checkout. It adapts the notebook training loop into a CLI with per-step checks, checkpoint output and experiment metadata. It is not a claim that every notebook visualization cell was reproduced unchanged.

| Setting | Value |
|---|---|
| Encoder | ViT-Tiny, 192 dim, 12 layers, 3 heads |
| Patch / input | 16 / 112 global, 48 local |
| Clip | 8 frames, stride 2 |
| Views | 1 global + 4 local |
| Token keep | 5 global / 1 local per-frame budget, IID |
| Projector | 192 → 1024 → 128 |
| Loss | global-local MSE + 0.06 × SIGReg (both sides receive gradients) |
| Optimizer | AdamW, lr 1e-4, weight decay 0.04 |
| Default | 5 steps, batch 4, seed 0 |

## Artifacts / gates

Every invocation creates `artifacts/<UTC timestamp>_<command>/`.

- `environment.json`: OS, architecture, Python, PyTorch, backend, pip freeze.
- `experiment.json`: locked upstream commit, resolved settings and data provenance (workshop).
- `metrics.jsonl`: per-step losses, gradient norm and wall time (workshop).
- `checkpoint.pt`: model state and (workshop) optimizer state, loaded back on CPU for tensor equality.
- `loss.png`: loss curve (workshop).
- `gate.json`: PASS/FAIL with metrics, or error/traceback. Missing file means incomplete run (e.g. process killed).

PASS means finite loss/gradients/parameters, nonzero aggregate gradient, parameter update, checkpoint integrity and (workshop) finite full-token eval embeddings. It does not demonstrate representation quality, lack of collapse, or industrial anomaly detection. The default synthetic run and real-data run must be distinguished when reporting evidence.

## Validation status at delivery

Five unit tests and the generic CPU smoke passed in the build environment. The original build-environment record predates target-machine execution. Docker and both CPU workshop runs later passed on Mac Studio; see docs/logs. Native MPS remains unverified. No model weights or benchmark results are fabricated. Top-level dependency versions are pinned; the complete installed dependency set is recorded by pip freeze, not prelocked with hashes. The upstream lock is generated on the first successful fetch, not shipped with a guessed hash.

## v0.3.0 — Sequence-aware Video Dataset / DataLoader

Manifest-backed train-only lazy RGB uint8 clips (THWC, batch BTHWC), configurable clip length and stride, deterministic shuffle, exhaustive metadata window audit and bounded pixel replay. No normalization or model training; square resize is an explicit QA transform. Default policies 4/1, 4/2, 8/1, 8/2 and 16/1 are exploratory candidates, not selected policies.

```bash
docker compose exec -T lab python -m pytest -q
SAMPLING=$(ls -dt artifacts/*_ipad-sampling | head -1)
docker compose exec -T lab python -m industrial_qa ipad-loader --devices S01 R01 --sampling-run "$SAMPLING"
```

Outputs: experiment.json, environment.json, policies.csv, loader.json, report.md, gate.json under artifacts/<UTC>_ipad-loader/. Target-machine CPU validation reported PASS: 62 tests, 84,350 windows, 10/10 sampling count and replay matches, no test images decoded. See [algorithm and observed results](docs/logs/v0.3.0.md). No new dependencies or data downloads.

## v0.3.1 — Grouped split and data leakage QA

Deterministic device-stratified video split with exact-content connected components, immutable split digest, cross-partition SHA-256 audit, sampled dHash review, and fit-only temporal sampling revalidation. Official test is locked for model selection; default test audit hashes file bytes without decoding pixels. Exact cross-partition overlap blocks split publication. Perceptual matches are review flags rather than proof of leakage.

```bash
docker compose exec -T lab python -m pytest -q
docker compose exec -T lab python -m industrial_qa ipad-split --devices S01 R01
```

Optional --audit-test-perceptual performs an independent sampled test-image audit only; no test labels/scores enter training or selection. Outputs under artifacts/<UTC>_ipad-split/. See [v0.3.1 specification](docs/logs/v0.3.1.md). Target-machine results: 73 tests PASS; real-data gate FAIL (50 cross-partition file hashes). Split lock and fit revalidation blocked; no final policy selected or model comparison approved.

## Sources / licenses

- Official code and workshop: https://github.com/MLO-lab/LeVJEPA
- Notebook: https://github.com/MLO-lab/LeVJEPA/blob/main/notebooks/training_workshop.ipynb
- Frame cache: https://huggingface.co/datasets/galilai-group/levjepa-workshop
- MPS: https://docs.pytorch.org/docs/stable/notes/mps.html

Use this sample for non-commercial research. Upstream has its own license terms (including non-commercial terms for adapted code as described by upstream); inspect the actual locked checkout's licenses and dataset conditions separately before reuse or redistribution. This archive includes only the wrapper and generated synthetic sample code, not upstream code or dataset files. Non-commercial intent alone does not grant rights to redistribute data.

Stop the service: `docker compose down`.

## v0.3.1.1 — Graph-based data quarantine

Replay the failed strict split, logically quarantine complete train components touching official-test file hashes, and re-audit the derived cohort. Original data and strict FAIL are preserved. This is test-hash-informed sanitation, not an untouched benchmark.

```bash
docker compose exec -T lab python -m pytest -q
SOURCE=artifacts/20261214T061338710202Z_ipad-split
docker compose exec -T lab python -m industrial_qa ipad-quarantine --devices S01 R01 --source-run "$SOURCE"
```

See [v0.3.1.1 specification](docs/logs/v0.3.1.1.md). Target-machine results: 80 tests PASS, derived exact gate PASS (50 to 0 hashes), 2 videos / 252 frames quarantined, fit-only revalidation complete. Near review pending; no semantic independence or model comparison approval.

## v0.3.2 — Experiment tracking

Local content-addressed registration and verification of the derived cohort; independently pinned split and record digests, source inventories, recorder code and environment. Near-duplicate review remains pending; no model comparison approved. See [v0.3.2 specification and commands](docs/logs/v0.3.2.md). Target-machine results: 90 tests PASS; registration and independent verification PASS; data replay verified. Near review remains pending.

## v0.4.0 — Frozen random ViT-Tiny

Bounded fit-only full-token inference using the locked upstream LeVJEPA Encoder, random seeded weights and no training. Default 32 clips; saved readout/patch arrays, checkpoint replay, covariance diagnostics and sealed parent-linked model record. See [v0.4.0 specification and commands](docs/logs/v0.4.0.md). Target-machine results: 99 tests PASS, actual upstream Encoder smoke PASS (32 clips, 4.28 s extraction, zero first-batch replay error). Independent artifact verification PASS twice; no model comparison approved.

## v0.4.0.1 — Latent covariance decomposition

Read-only decomposition of sealed v0.4.0 readouts and frame-mean patch features into within/between-device sample covariance, device-specific effective rank and global PC1 attribution. Reversal distances joined by explicit clip identity. No new model inference or raw image decoding. See [algorithm and commands](docs/logs/v0.4.0.1.md). 106 tests, covariance decomposition (0.978 s) and independent artifact verification (40.85 ms) PASS. Between-device trace fractions 97.55% readout and 98.38% frame-mean patch. Comparative QA remains blocked.

## v0.4.1 — Non-predictive baseline scores

Fit-only pixel, motion and saved random readout RMSE scores with pooled and device-conditioned equal-video-weight leave-one-video-out references. Replays the exact v0.4.0 clip pixel digest, with no new encoder inference. No labels, threshold or comparative evaluation. See [algorithm and commands](docs/logs/v0.4.1.md). Actual fit-only baseline run PASS (192/192 scores, exact pixel replay, 12.46 s); 114 tests PASS, artifact verification PASS twice.

## v0.4.2 — Frozen pretrained DINOv2 control

Pinned DINOv2 ViT-S/14, fit-only exact pixel replay, frame CLS and temporal mean, covariance decomposition and sequence-excluded scoring. 121 tests, actual inference and artifact verification PASS; 64/64 scores, numerical diagnostics recorded. See [algorithm and execution log](docs/logs/v0.4.2.md).

## v0.5.0 — Bounded LeVJEPA fit training

Matched 32-clip cohort, random-control initialization, official upstream view/invariance/SIGReg recipe, balanced 16-step CPU smoke, checkpoint readback and fit covariance diagnostics. Explicit presumed-normal assumption; no held-out evaluation. See [algorithm and commands](docs/logs/v0.5.0.md). 129 tests, fit training and artifact verification PASS; domain concentration warning; scientific QA pending.

## v0.5.0.1 — Matched concentration diagnostics

Read-only sealed fit feature analysis: absolute covariance ratios, pooled/within/device CKA, scale-normalized reversal and optional identity-verified initial projector reconstruction. No image decoding or training. See [algorithm and commands](docs/logs/v0.5.0.1.md). 138 tests, concentration diagnostics and artifact verification PASS; scientific QA pending.

## v0.5.0.2 — SIGReg weight ablation

Four matched fixed-seed arms, baseline replay gate, checkpoint verification and concentration diagnostics. See [algorithm and commands](docs/logs/v0.5.0.2.md). 148 tests, four-arm execution and artifact verification PASS; no scientific selection.

## v0.5.0.3 — Frozen masked-view ECF diagnostics

Matched finite-cohort subsampling across four frozen checkpoints; normalized/raw SIGReg and theoretical ECF error, upstream formula checks, eval-mode BatchNorm. 158 tests, ECF diagnostics and artifact verification PASS; scientific QA pending. See [algorithm and results](docs/logs/v0.5.0.3.md).

## v0.5.0.4 — View / token sampling ablation

Four matched arms at fixed lambda, batch size and initialization; strict baseline replay, one-factor changes to global/local token budgets or local crop scale. See [protocol and commands](docs/logs/v0.5.0.4.md). 168 tests, four-arm execution and artifact verification PASS; scientific QA pending.

## v0.5.1 — Representation assessment

Read-only matched fit-cohort assessment of nine distinct representation conditions, device identity probe, within-device pixel and reference CKA, motion proxy association and temporal lag geometry. See [protocol and commands](docs/logs/v0.5.1.md). 178 tests and nine-condition assessment PASS; separate artifact verification status pending; held-out scientific QA remains blocked.

## v0.6.0 — Causal latent dynamics baselines

Nine frozen representation conditions; causal-prefix re-extraction, same-device leave-one-video-out forecasting with persistence, constant velocity and direct dual ridge. See [protocol and commands](docs/logs/v0.6.0.md). 188 tests, causal prediction and artifact verification PASS; scientific QA pending; scientific QA remains blocked.

## v0.6.1 — Lightweight nonlinear latent predictor

Fold-local PCA, mean displacement, matched linear and Gaussian kernel ridge, and shifted-target controls on sealed causal latents. See [protocol and commands](docs/logs/v0.6.1.md). 199 tests, nine-condition execution, parent replay and standalone verification PASS; scientific QA pending; scientific QA remains blocked.

## v0.6.2 — Predictive residual diagnostics

Nested video-excluded reference residuals, robust MAD and empirical rank scores across four horizons. Fit only; no anomaly decisions or thresholds. See [protocol](docs/logs/v0.6.2.md). 211 tests, nested residual execution, parent replay and standalone verification PASS; scientific QA pending.

## v0.6.2.1 — Data quality review support

Generate a local read-only review packet for all retained near-duplicate candidates and fit residual clips. The packet includes paired image sheets, local grayscale/temporal diagnostics, per-horizon residual timelines, and an unreviewed CSV template. See [reproduction and scope](docs/logs/v0.6.2.1.md). Target-machine execution and 230 tests PASS reported; standalone verification PASS; human review remains pending. No threshold, split change or scientific approval is implied.

## v0.6.2.2 — Extended temporal similarity diagnostics

Read-only multi-anchor 16/32-frame comparison with bounded lag search, signed-change and motion-weighted appearance metrics on the sealed prior candidates. See [algorithm and reproduction](docs/logs/v0.6.2.2.md). Target-machine 244 tests, 458-pair execution and standalone verification PASS reported; scientific review pending; no duplicate or model decision.

## v0.7.0 — Sim-to-real latent predictor transfer

Four predictor schedules on all nine sealed frozen representations, matched full-batch updates and a real-exposure control. Real fit-video exclusion only; no encoder adaptation, test or validation evaluation. See [protocol and reproduction](docs/logs/v0.7.0.md). 259 tests, target execution and standalone verification PASS; scientific review pending.

## v0.7.1 — Robustness and ablations

[Protocol and reproduction](docs/logs/v0.7.1.md): paired real-video subsets, adaptation, amplitude, regularization, query perturbation and context controls; parent replay. 274 tests, target execution and standalone verification PASS. Fit-only, no scientific approval.

## v0.8.0 — Independent QA

[Protocol and reproduction](docs/logs/v0.8.0.md). Independent sealed-score audit, descriptive uncertainty, failure cases, artificial frame/event metric checks. 291 tests, target execution and standalone verification PASS; official test locked.

## v0.8.1 — Resource and Portability Evaluation

[Protocol and reproduction](docs/logs/v0.8.1.md). NumPy64 and Torch CPU32 latent forecast latency, optional native MPS32, numerical parity, memory footprint and independent QA throughput. 302 tests, Docker CPU execution and standalone verification PASS; native MPS unverified. No end-to-end encoder or scientific performance claim.

## v0.9.0 — Integrated Research Demo

[Protocol and reproduction](docs/logs/v0.9.0.md). Generate a local self-contained interactive index.html and dashboard.json from verified v0.8.1 CPU artifacts. 9 representations × 20 configurations × 16 real fit clips × 4 horizons; all decisions ABSTAIN, threshold unset. No web server, network or live inference. 319 tests, demo generation and standalone verification PASS; initial browser rendering evidenced by maintainer PDF. Interactive selector/button checks not yet reported.

## v1.0.0 — Research release

[Research findings and limitations](docs/RESEARCH_RELEASE.md) · [Reproducibility guide](docs/REPRODUCIBILITY.md) · [Version log](docs/logs/v1.0.0.md). A local source snapshot and aggregate research evidence, not a pretrained model or dataset distribution. CPU engineering release complete: 338 tests, 111-file source archive, 180 aggregate condition/config rows, generation and standalone verification PASS. Scientific validation pending, no anomaly threshold, official test locked, native MPS unverified. No commercial or production clearance.

The observed release packet was generated from source commit `a4b6463112876e345b059f77f68ad54c6bb9e7ac`; its sealed record SHA-256 is `fd5fec11cf675945fe454eb7a9beb578c5a55667a628d0659b242191e2eb6e32`. See the version log for exact run IDs and verification scope. The subsequent documentation-only closeout does not change the historical archive or claim a new execution.
