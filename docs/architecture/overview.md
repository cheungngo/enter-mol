# EnterMol Scientific Architecture

EnterMol places the **versioned Scientific Evidence Registry**—not an LLM, molecular viewer, or single foundation checkpoint—at the center of its modular monolith.

## Algorithmic Foundations Inspired by `enter.grok.me`

1. **Hard-Filter Manuscript Scope (`HardFilterEvidenceRetriever`)**: Manuscript, topic, and evidence-type selections operate as strict Boolean set-restriction predicates prior to BM25 + 4-gram cosine Reciprocal Rank Fusion (`EQ-0005`), never as soft ranking boosts.
2. **Typed Edge Algebra (`PremiseClosureEngine`)**: Distinguishes `DECLARED_PREREQUISITE` (green) from `SOURCE_DEPENDENCY`, `SEPARATION` (amber), `CONTRADICTION` (red), and `EMERGENCE_PROPOSAL` (purple, `BAR_INCREMENT = 0`).
3. **Observational Fibre Identifiability (`ObservationalFibreAuditor`)**: Quantifies whether biological/physical property $y$ factors through molecular representation $\Phi(x)$ and computes the empirical modulus of continuity $\omega(\delta)$ (`EQ-0004`).
4. **Segmented Problem Bar Ledger (`ProblemBarLedger`)**: Tracks `FILLED`, `MUTED` (non-counting), and `EMPTY` segments with a hard terminal-bar-open invariant on unresolved standing problems (`PROBLEM-001`..`PROBLEM-006`).
5. **Non-Promotional Conjecture Pilots (`evaluate_pilot_formula`)**: Interactive parameter recalculation never mutates `status` or promotes `premise_eligible`.
