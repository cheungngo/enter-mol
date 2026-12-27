# Migration Guide: EnterMol v0.1.0 → v0.2.0 (`ENTER-MOL-Λ2`)

- **Backward Compatibility**: All v0.1.0 Python imports, `/api/v1/*` FastAPI endpoints, `SEP-001`..`SEP-010` IDs, `EQ-0001`..`EQ-0005`, `HYP-0001`..`HYP-0004`, and `PROBLEM-001`..`PROBLEM-006` are preserved intact.
- **Standardized v2 API**: New integrations should target `/api/v2/*`, where every response carries the `schema_version: "2.0"` scientific envelope (`evidence_ids`, `host_ids`, `applicable_rules`, `assumptions`, `limitations`, `missing_evidence`, `provenance`).
- **Cross-Repository Envelopes**: Exchanges with `enter-genomics` and `enter-conjectures` use `EnterEvidenceEnvelope` (`enter-evidence-envelope/v1`) with `premise_import: "EXPLICIT_ONLY"` and `verification_transfer: false`.
