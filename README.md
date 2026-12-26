# λ EnterMol — An Open Molecular Intelligence Research Platform (`v0.1.0`)

> **Registered molecular manuscripts, structures, models, and benchmarks—kept distinct.**

**EnterMol** is a CPU-first scientific research operating system for computational chemistry, structural bioinformatics, and drug discovery. Rather than wrapping individual AI checkpoints in an undifferentiated chat interface, EnterMol places a **versioned Scientific Evidence Registry** at the center of six scientific pillars—combining literature provenance, molecular descriptors, 3D structural validation, conformer/MD physics, ADMET calibration, and leakage-aware benchmarking.

---

## Algorithmic Design Inspired by `enter.grok.me`

EnterMol adapts five core algorithmic principles from **Enter Calculus Companion (`enter.grok.me`)** directly to computational molecular science:

1. **Hard-Filter Manuscript Scope (`HardFilterEvidenceRetriever`)**: Selecting publications, topics, or evidence classes (`exclude_preprints`, `require_independent_reproduction`) applies an exact **Boolean set-restriction predicate** prior to BM25Okapi + 4-gram cosine Reciprocal Rank Fusion (`EQ-0005`)—never a soft ranking boost that leaks out-of-scope preprints into grounded answers.
2. **Three Epistemic Reasoning Modes (`Grounded` · `Develop` · `Plain`)**:
   - `Grounded`: Answers strictly from registered passages and benchmark claims, separating original publications, independent benchmarks, dataset leakage caveats, experimental measurements, and unresolved problems.
   - `Develop`: Drafts falsification plans solely from registered open problems and scope limits, printing `DECLARED_PREREQUISITE` passages in full and tagging outputs `PROPOSAL (BAR_INCREMENT = 0)`.
   - `Plain`: Explains findings and physical limitations (such as why high `ipTM` poses can still drift out in water) without domain jargon while preserving separation rules.
3. **Typed Connection Algebra & Non-Transitive Premise Closure (`PremiseClosureEngine`)**: Distinguishes `DECLARED_PREREQUISITE` (green), `SOURCE_DEPENDENCY` (slate), `SEPARATION` (amber), `CONTRADICTION` (red), and `EMERGENCE_PROPOSAL` (purple). A connection line is never an automatic license to treat one paper's claim or an `Emergence` bridge as another's formal premise.
4. **Observational Fibre Identifiability & Modulus of Continuity (`ObservationalFibreAuditor`)**: Tests whether a target molecular property $y$ (e.g., $\text{p}K_i$ or conformer energy) is constant on observational fibres $\Phi^{-1}(o)$ (detecting 2D chirality-blind stereoisomer collisions and high-`ipTM` decoy cliffs) and computes the empirical modulus of continuity $\omega(\delta) = \sup \{|y_1 - y_2| : d_{\mathcal{O}}(\Phi_1, \Phi_2) \le \delta\}$ (`EQ-0004`).
5. **Segmented Open-Problem Bars & Non-Promotional Conjecture Pilots (`ProblemBarLedger`)**: Standing problems (`PROBLEM-001`..`PROBLEM-006`) separate `FILLED` verified sub-results from `MUTED` non-counting records (`BAR_INCREMENT = 0`) and enforce a **Terminal-Bar Open Invariant**. Conjecture cards (`HYP-0001`..`HYP-0004`) specify `held_fixed`, `asserted`, and `explicitly_refused` clauses alongside interactive mathematical pilot formulas whose recalculation never promotes conjecture status.

---

## Ten Executable Scientific Separation Rules (`SEP-001`..`SEP-010`)

| Rule | Enforced Invariant |
|---|---|
| `SEP-001` | `Prediction != Measurement` (`Lifted.missing` prevents silent `0.0` imputation) |
| `SEP-002` | `Confidence != Accuracy` (`pLDDT` / `ipTM` != coordinate RMSD or binding specificity) |
| `SEP-003` | `Affinity estimate != Experimental affinity` (Boltz-2 continuous `log10(IC50)` != binary binder probability != wet-lab $K_d$) |
| `SEP-004` | `Structural similarity != Functional equivalence` |
| `SEP-005` | `Physical validity != Biological activity` (PoseBusters steric pass != active binder) |
| `SEP-006` | `Simulation stability != Experimental validation` (20–40 ns MD retention != clinical/assay proof) |
| `SEP-007` | `Generated explanation != Established mechanism` (TxGemma-Chat rationale != biological mechanism) |
| `SEP-008` | `Published result != Independently reproduced result` (`AUTHOR_REPORTED` != `REPRODUCED`) |
| `SEP-009` | `Open-source code != Unrestricted model weights` (8-axis license ledger across code, weights, data, outputs) |
| `SEP-010` | `Proposed synthetic route != Successful synthesis` (RxnFlow reaction template != isolated wet-lab yield) |

---

## Monorepo Layout

```text
enter-mol/
├── apps/
│   ├── api/            # FastAPI REST service + standalone λ EnterMol Companion UI
│   ├── cli/            # `entermol` command-line research interface
│   ├── web/            # Next.js + TypeScript + Tailwind 12-route research workspace
│   └── worker/         # CPU/GPU task runners & scheduled scientific observatory
├── packages/
│   ├── core/           # Canonical entities, Lifted[T] (⊥_MISS != 0.0), Result[T], units, AST guard
│   ├── chemistry/      # SMILES valence parser, descriptors, Murcko scaffolds, Morgan FPs, 2D SVG
│   ├── structure/      # PDB/mmCIF parsers, Kabsch SVD alignment, TM-score, lDDT, PoseBusters check
│   ├── physics/        # Boltzmann conformers, MLIP vs DFT evaluation, MD drift & water dG_solv
│   ├── therapeutics/   # ADMET classification/regression, ECE/Brier calibration, conformal intervals
│   ├── literature/     # Hard-filter BM25 + 4-gram RRF retriever, passage SHA-256 witnesses, sanitizers
│   ├── evidence/       # SEP-001..010 engine, ContradictionDetector, PremiseClosureEngine, ProblemBarLedger
│   ├── registry/       # Versioned YAML loader, collision detector, 8-axis commercial license auditor
│   ├── benchmarks/     # ObservationalFibreAuditor, scaffold/temporal leakage audit, paired bootstrap
│   ├── agents/         # Grounded/Develop/Plain companion, ReviewerAgent, Observatory report generator
│   └── visualization/  # Modulus-of-continuity SVG plots, Mol* layer specs, Cytoscape graph exporter
├── adapters/           # Isolated adapters: Boltz-2, OpenFold3, Chai-1, Protenix, MACE-OFF, AIMNet2, OpenMM, TxGemma
├── registry/           # Human-readable YAML records (models, papers, datasets, claims, equations, hypotheses, problems)
├── workflows/          # Reproducible analytical pipeline templates
├── benchmarks/         # Benchmark manifests, PDB complex fixtures, and DFT reference conformers
├── docs/               # Architecture overview, separation rules, model cards, and ADRs
└── tests/              # Unit, scientific, integration, regression, and e2e pytest suites
```

---

## Quickstart (CPU-First Profile)

```bash
# 1. Install in editable mode
pip install -e ".[api,dev]"

# 2. Verify scientific registry integrity & standing ledger locks
entermol verify-ledger

# 3. Ask an evidence-grounded research question
entermol ask "How well does Boltz-2 generalize to novel scaffolds and 40 ns MD drift?" --mode grounded

# 4. Inspect chemical descriptors & Murcko scaffold
entermol molecule "CC(=O)Nc1ccc(O)cc1" --name "Paracetamol"

# 5. Compare predicted vs reference 3D complex with Kabsch RMSD + PoseBusters clash check
entermol structure-compare benchmarks/fixtures/tyk2_complex_clashing_pred.pdb benchmarks/fixtures/tyk2_complex_ref.pdb

# 6. Generate the 2025-2026 Molecular Intelligence Observatory Report (MVP Acceptance Test)
entermol report --period "2025-2026"

# 7. Run dual-mode verification suite (standard + python -O optimized)
python3 -m pytest && python3 -O -m pytest

# 8. Launch the API + standalone Companion Workspace at http://localhost:8000
uvicorn entermol.api.main:app --reload --port 8000
```

## License

MIT License (`LICENSE`). Individual registered third-party model cards inside `registry/models/` carry distinct 8-axis licensing metadata (`SEP-009`).
