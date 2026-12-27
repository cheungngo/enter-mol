# λ EnterMol — An Open Molecular Intelligence Research Platform

**Version `0.2.0` · Release Codename: `ENTER-MOL-Λ2`**

> **Registered molecular manuscripts, structures, ensembles, models, simulations, cellular observations, and benchmarks—kept distinct.**

EnterMol is a CPU-first scientific research operating system for computational chemistry, structural bioinformatics, molecular physics, cellular perturbation analysis, and molecular evidence assessment.

Rather than treating every model output as a scientific conclusion, EnterMol places a versioned **Molecular Evidence Calculus** at the center of **eight scientific pillars** connected by **three cross-cutting engines**—inspired directly by the epistemic architecture of **Enter Calculus Companion (`enter.grok.me`)**.

Its scientific infrastructure includes:

- **Hard-filtered scientific evidence retrieval (`EQ-0117`)**: Strict Boolean scope restriction across manuscripts, hosts, dataset versions, and preprints prior to 5-channel Reciprocal Rank Fusion
- **Explicit scientific host contracts (`ScientificHost`, `EQ-0101`)**: Prevents comparing or aggregating numbers generated under incompatible levels of theory, reference conventions, units, or metric revisions
- **Non-transitive premise closure (`PremiseClosureEngine`)**: 12-kind typed connection algebra enforcing `SUPERSEDES != DECLARED_PREREQUISITE` and tracking shared model/dataset lineage (`SEP-036`)
- **Forty executable scientific separation rules (`SEP-001`..`SEP-040`)**: Enforced across domain objects, CLI, REST API v1/v2, Companion answers, and registry verification
- **Observational fibre identifiability (`packages/identifiability/`, `EQ-0102`..`EQ-0105`)**: $O(n)$ exact fibre collision detection, minimax reconstruction error lower bounds $D_f(o)/2$, and interval-certified target separation $D_{\mathrm{cert}}$
- **Empirical moduli of continuity (`EQ-0106`)**: Sensitivity curves $\omega(\delta)$ distinguishing `EMPIRICAL_EXACT` from `EMPIRICAL_APPROXIMATE` certificates without zero-imputing empty neighborhoods
- **Conditional scientific bridge contracts (`EQ-0116`)**: Refuses automatic cross-layer leaps across structure, energy, affinity, cellular response, and clinical effectiveness (`BAR_INCREMENT = 0`)
- **Conformational ensemble & universal atomistic auditing (`packages/ensembles/`, `packages/atomistic/`)**: CPU-first artifact auditing for BioEmu v1, BioEmu-2, MACE-OFF, AIMNet2, and Meta FAIR UMA (`UMA-S-1.2.1`)
- **Generative design, RLVR reasoning & cellular intelligence (`packages/design/`, `packages/chemistry/reasoning/`, `packages/perturbation/`)**: Outcome denominator audits, `ether0` verifiable answer accounting, and strict separation between `Tahoe-100M`, `cell-eval` (2025), and `cell-eval2` (2026 unseen-cell-line CRISPRi)
- **Leakage-aware benchmark intelligence (`VIEW-001`..`VIEW-008`, `EQ-0109`..`EQ-0110`)**: Multi-axis leakage matrices, common temporal post-cutoff cohorts $T_{\mathrm{common}} = \max_j T_j$, and group-aware paired bootstrap
- **Context-specific credibility dossiers (`packages/credibility/`, `EQ-0115`)**: Non-compensatory Context-of-Use readiness checks, checkpoint-specific 8-axis licensing (`FAIR-Chemistry-License-v1` vs `MIT`/`Apache-2.0`), and versioned regulatory references
- **Segmented standing open problems (`PROBLEM-001`..`PROBLEM-016`) & non-promotional conjecture pilots (`HYP-0001`..`HYP-0008`)**

EnterMol distinguishes what a model generates, what a simulation computes, what a publication reports, what an independent evaluation reproduces, and what an experiment actually establishes.

---

## Eight Scientific Pillars & Three Horizontal Engines

| Pillar | Scientific Domain | Package(s) | Key v0.2.0 Capabilities |
|---|---|---|---|
| **P1** | Scientific Literature | `packages/literature` | Hard-scope Boolean retrieval 2.0, SHA-256 passage witnesses, untrusted text sanitizer |
| **P2** | Molecular Chemistry & RLVR | `packages/chemistry` | SMILES parser, Murcko scaffolds, Morgan FPs, `ether0` verifiable answer accounting |
| **P3** | Structural & Ensemble Intelligence | `packages/structure`, `packages/ensembles` | Kabsch RMSD/TM-score/lDDT, PoseBusters checks, BioEmu v1 & BioEmu-2 sample semantics |
| **P4** | Molecular & Atomistic Physics | `packages/physics`, `packages/atomistic` | 10-axis DFT reference comparability, shift-invariant $\Delta E$ MAE, 3N vs vector force RMSE |
| **P5** | Therapeutics | `packages/therapeutics` | ADMET calibration, split-conformal intervals, TxGemma predict-vs-chat separation |
| **P6** | Scientific Benchmarking | `packages/benchmarks` | Multi-axis leakage, `VIEW-001`..`VIEW-008`, common temporal cohorts, grouped paired bootstrap |
| **P7** | Cellular Intelligence | `packages/perturbation` | Tahoe-100M / State / `cell-eval` vs `cell-eval2` modality guards, `enter-evidence-envelope/v1` |
| **P8** | Generative Design Provenance | `packages/design` | BindCraft/BoltzGen/RFdiffusion3/Chai-2/IsoDDE availability splits & denominator audits |

Connected by:
1. **Molecular Evidence Calculus (MEC)** — `packages/evidence/`, `packages/core/scientific_host.py`
2. **Scientific Identifiability Engine (SIE)** — `packages/identifiability/`
3. **Credibility, Licensing & Reproducibility Engine (CLRE)** — `packages/credibility/`

---

## Quickstart (CPU-First Profile)

```bash
# 1. Install in editable CPU-first mode
python3 -m pip install -e ".[api,dev]"

# 2. Run the full v0.2.0 release verification suite (strict ledger + AST guard + dual-mode pytest)
make verify-v02

# 3. Inspect model provenance & FAIR Chemistry License v1 distinctions
entermol model inspect uma-s-1.2.1

# 4. Audit BioEmu-2 conformational ensemble sample semantics on CPU
entermol ensemble audit benchmarks/fixtures/ensemble-record.yaml

# 5. Compare atomistic reference evaluations with automatic unit conversion & theory checks
entermol atomistic compare benchmarks/retrospective/uma.json benchmarks/retrospective/mace.json

# 6. Audit observational fibre collisions & minimax reconstruction error bounds
entermol fibre audit --input benchmarks/synthetic/fibre-collisions.csv

# 7. Inspect conditional bridge requirements & context-specific credibility dossiers
entermol bridge explain BRIDGE-0001
entermol credibility dossier --context COU-0001

# 8. Query the 6-mode EnterMol Companion (grounded | develop | plain | compare | review | audit)
entermol ask "Does BioEmu-2 establish experimentally calibrated equilibrium populations?" --mode grounded
entermol ask "Is UMA more accurate than MACE?" --mode compare
entermol ask "Does agreement between two predictive models establish experimental activity?" --mode review

# 9. Launch the FastAPI v1 + v2 service & standalone paper-ink Companion Workspace
uvicorn entermol.api.main:app --reload --port 8000
```

## License

MIT License (`LICENSE`). Third-party registered checkpoints in `registry/models/` and `registry/licenses/` carry independent 8-axis licensing metadata (`SEP-009`).
