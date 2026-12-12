# Development history

| Version | Objective | Implementation | Gate | Status at delivery |
|---|---|---|---|---|
| v0.1.0 | Establish reproducible research environment | Compose ARM64 CPU + native MPS path; finite forward/backward; parameter update; checkpoint readback | Unit tests and CPU/MPS smoke | CPU tests and smoke PASS in build environment; Docker and MPS pending |
| v0.1.1 | Reproduce official workshop recipe in a headless runner | Direct upstream components; synthetic/Walking Tours data paths; per-step metrics; full-token eval; checkpoint and commit tracking | Synthetic integration and real-data workshop finite; gradient and weight update; checkpoint integrity | Implementation packaged; upstream runtime, Docker and MPS pending |

## Decisions

- CPU-only Docker for portability; native MPS for acceleration on Mac. No GPU passthrough claim.
- Preserve upstream ViT-Tiny and loss; lower the initial batch and step counts. The augmentation backend is explicit.
- Do not vendor non-commercial upstream code or external datasets. Resolve and record provenance at setup.
- IPAD, anomaly detection, JAX migration, and independent model-performance QA remain out of scope.
- Gate success is an execution integrity claim, not a scientific hypothesis test.
