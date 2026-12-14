# Research and development documentation

Project: Industrial World Model QA  
Planning baseline: 2026-12-12 (JST), implementation v0.2.2.

The project is a non-commercial research harness for lightweight industrial video representation, predictive dynamics and independently evaluated anomaly detection. The documents below define the proposed destination and the gates for reaching it; they are not claims that the target system already exists.

| Document | Purpose |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Version-by-version implementation sequence and dependencies |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Target architecture, data contracts and separation of responsibilities |
| [RESEARCH_HYPOTHESES.md](RESEARCH_HYPOTHESES.md) | Falsifiable hypotheses, controls, metrics and analysis protocol |
| [DEVELOPMENT_RULES.md](DEVELOPMENT_RULES.md) | Shared engineering, research integrity and documentation rules |
| [MILESTONES.md](MILESTONES.md) | Evidence-based phase completion criteria and decision points |
| [logs/README.md](logs/README.md) | Version-specific algorithms, execution evidence and decisions |
| [development_history.md](development_history.md) | Historical initial delivery record |

The versioned logs are authoritative for observed results. Planning documents are authoritative for intended scope and proposed protocol, subject to explicit revision. A successful execution gate does not imply scientific success. Record design changes and their rationale in the relevant version log before adopting them.

Current engineering milestone: v1.0.0 CPU research release generation and standalone verification PASS (338 tests). Scientific validation and locked test remain pending.

- [RESEARCH_RELEASE.md](RESEARCH_RELEASE.md): observed architecture, research findings, negative results, limitations and scope.
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md): release generation, verification, prerequisites and clean-checkout reproduction boundaries.
