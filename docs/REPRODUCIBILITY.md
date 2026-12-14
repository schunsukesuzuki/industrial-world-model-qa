# Reproducibility guide — v1.0.0

## Environment and input requirements

Mac Studio M1 / arm64 Docker CPU is the observed engineering environment. Python 3.12 container; requirements.txt and upstream.lock.json pin dependencies and upstream commit. Native MPS remains unverified. Install Docker Desktop and Git. From a clean repository checkout, use docker compose up -d --build; data, checkpoints, vendor and artifacts are local and ignored by Git. A fresh checkout does not contain IPAD, DINOv2 weights, upstream checkout or historical run artifacts. Obtain these only with applicable rights; follow versioned logs in order. No secrets, media or weights are included in the release packet. Do not overwrite previous run directories.

## Reproduce the release packet on the existing verified workspace

```bash
git pull --ff-only origin main
git fetch origin
docker compose exec -T lab python -m pytest -q
DEMO=artifacts/20261214T145657987408Z_ipad-research-demo
DEMO_PIN=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["record_sha256"])' "$DEMO/gate.json")
docker compose exec -T lab python -m industrial_qa ipad-research-release \
  --run "$DEMO" --record-sha256 "$DEMO_PIN"
REL=$(ls -dt artifacts/*_ipad-research-release | head -1)
cat "$REL/report.md"
cat "$REL/gate.json"
PIN=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["record_sha256"])' "$REL/gate.json")
docker compose exec -T lab python -m industrial_qa ipad-research-release-verify --run "$REL" --record-sha256 "$PIN"
```

Prefer previously retained independent pins; extracting one from a local gate establishes local consistency, not external authenticity. The exact v0.9.0 demo pin was not supplied in the maintainer console excerpt. The CLI requires clean Git status (including untracked nonignored files); if dirty, preserve local changes and resolve them explicitly, do not delete them to satisfy the gate.

## Packet contents

| Artifact | Contract |
|---|---|
| source.zip | Fixed-order text/code allowlist from committed bytes; no dataset, weights, vendor, local run artifacts or environment files |
| source_manifest.json | Each archived path, byte length, SHA-256 |
| research_summary.json | 180 aggregated condition/config rows, horizon means, paired descriptive ranges where available, resource summaries, lineage; no per-clip records or images |
| RESEARCH_RELEASE.md / REPRODUCIBILITY.md | Release scope, findings and steps, byte-matched to archive |
| experiment.json / code.json / environment.json | Source commit, source content signature, pinned demo lineage and current recording environment |
| report.md / metrics.json / record.json / gate.json | Human-readable summary, gate metrics, inventory and pin |

Source ZIP timestamps and member order fixed; compressed bytes may vary with zlib implementation. Verify uncompressed member digests, path allowlist, inventory and size limits. Release verifier rechecks full v0.9.0 ancestry, deterministic dashboard replay and aggregate summary equality. It does not rerun training, inference, resource timing or browser interaction. A clean-room reproduction from authorized inputs is a separate future verification. Archived source includes selected documentation, not necessarily every tracked auxiliary file. Runtime environment output may contain local dependency paths; review before any sharing. The packet stays local; no external distribution permission implied.

## Historical replay path

Start with [versioned logs](logs/README.md), [architecture](ARCHITECTURE.md) and [roadmap](ROADMAP.md). Original acquisition/profile, group split strict failure, derived quarantine, registry, representation and ablations, causal prediction, residual diagnostics, review and transfer all have version-specific commands and evidence. Restore each version's matching commit/branch if running historical experiments; do not assume current dependency availability or identical floating-point/hardware timing. Preserve old pins and records; fresh executions generate distinct UTC run IDs. Do not use official validation/test data for calibration or scientific evaluation until authorization and protocol prerequisites are resolved. Current release only verifies local sealed ancestors; no external attestation or independent end-to-end reproduction.
