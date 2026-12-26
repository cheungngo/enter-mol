# ADR 001: CPU-First Modular Monolith Centered on an Evidence Registry

- **Status**: Accepted (2026-12-27)
- **Decision**: Deploy EnterMol as a CPU-first modular monolith (FastAPI + Next.js + SQLite/PostgreSQL + isolated model result adapters) centered on human-readable YAML registry records and typed `Lifted[T]` / `Result[T]` contracts.
- **Consequences**: Researchers can run the full registry, descriptors, Kabsch/PoseBusters checks, leakage/fibre audits, and companion Q&A on an 8-core laptop without mandatory GPU clusters, while heavy co-folding or MLIP inference runs attach cleanly through isolated adapters.
