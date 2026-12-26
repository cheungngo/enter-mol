# Kubernetes Profile (Deferred by Modular-Monolith Rule)

Per ADR-001 (`docs/decisions/001-modular-monolith-and-evidence-center.md`), EnterMol starts with a CPU-first modular monolith orchestrated via Docker Compose. Escalate to Kubernetes GPU worker pools only when measured batch co-folding or MLIP trajectory evaluation throughput requires multi-node scheduling.
