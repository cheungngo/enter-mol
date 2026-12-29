# λ EnterMol `v1.0.0` (`ENTER-MOL-Λ7` · `EC-2026 · EMOL04–EMOL09 · Λ7`)

**Contract-Checked Platform for Molecular Identifiability, Minimax Noisy Recovery, Evidence Sufficiency, Quantitative Stability & Constructive Scientific Obstruction Certificates**

EnterMol (`v1.0.0`, release codename **`ENTER-MOL-Λ7`**) is a contract-checked computational molecular science and translational drug-discovery platform grounded on the epistemic discipline of **[Enter Calculus Companion (`enter.grok.me`)](https://enter.grok.me/)**:

> **An identifiable quantity is not necessarily a stably recoverable quantity — and a computation that cannot establish its conclusion returns a constructive ambiguity witness, missing-evidence certificate, or explicit mathematical obstruction rather than manufacturing a successful verdict.**

## Tri-Repository Architecture

| Repository | Scientific Role |
|---|---|
| **`enter-genomics`** (11 packages) | What human genetic, single-cell, spatial, colocalization, MR, and TWAS evidence suggests |
| **`enter-mol`** (`v1.0.0` · `ENTER-MOL-Λ7`) | What molecular identities, assays, structures, ensembles, PK/PD exposure, safety tensors, and contract-checked minimax recovery certificates establish |
| **`enter-conjectures`** | Which scientific hypotheses and open problems remain supported, contradicted, or unresolved (`BAR_INCREMENT = 0`) |

## Key Advances in `v1.0.0` (`ENTER-MOL-Λ7` — Minimax Recovery, Evidence Sufficiency & Extended Companion Crosswalk)

1. **`TRACE` 3.0 Multi-Ledger & Claim-Specific Certificate Synthesis (`entermol.calculus.trace`)**:
   - **Multi-Ledger Measurement Accounting (`UPG-01`, `UPG-16`, `SEP-084`, `SEP-101`)**: Preserves censored-free exact point fibres while routing left-, right-, and interval-censored assays into a separate $O(k \log k)$ convex piecewise-quadratic sweep-line & Manski/Turnbull interval ledger (`ALG-CENS-2`).
   - **Claim-Specific Verdicts (`UPG-24`)**: Separately certifies `observed_sample_bound`, `interval_censored_bound`, `population_generalization`, `structural_identifiability`, `numerical_stability`, `cross_host_transport`, and `formal_proof` (`UNEVALUATED` unless compiled).
   - **Air-Gapped 8-Check Offline Replay Verifier (`ALG-TRACE-SYNTH-1`, `SEP-120`, `SEP-136`)**: Replays SHA-256 snapshot integrity, Boolean premise closure, IEEE-754 float64 bounds, and standing non-promotional locks without equating JSON replay with Lean 4 kernel compilation.
2. **Core Minimax Recovery, Nuisance Projection & Constructive Obstruction Engines**:
   - **Exact Noisy Scalar Recovery Radius (`ALG-NRR-1`, `Em07-B`, `SEP-121`)**: $R^*(\delta) = \frac{1}{2}\omega_Q(2\delta)$ over declared finite hypothesis families, plus linear target nullspace defect $D_Q = \|Q(I - O^+ O)\|_2$, noise amplification $K_Q = \|Q O^+\|_2$, and exact 1-D SVD convex bias–noise recovery frontier (`ALG-BNF-1`).
   - **Target-Specific Nuisance Observability (`ALG-NPTO-1`, `Em13-A`, `SEP-123`)** & **Constructive Non-Identifiability Witnesses (`ALG-NIW-1`, `Em07-A`, `Math05-C`, `SEP-122`)**: Constructs explicit observation-preserving pairs $(x_+, x_-)$ with $O x_+ = O x_-$ and $Q x_+ \ne Q x_-$.
   - **Minimum Missing-Evidence Supply (`ALG-MSEC-1`, `Res-Supply-A`, `SEP-124`)** & **Joint Evidence Nullspace / Duplication Auditing (`ALG-JEND-1`, `Fibre-Res-A`, `SEP-125`)**: Separates structural rank novelty from statistical precision and provenance independence.
3. **24 Upgraded Algorithms (`UPG-01`..`UPG-24`) & 24 Net-New Engines (`NEW-01`..`NEW-24` → 51 Cataloged `ALG-*` Engines)**:
   - Exact `Fraction`-boundary conformal order-statistic feasibility & `Oai265-B`/`Oai277-A` Mondrian refusal + Binomial Conformal Risk Control (`ALG-CAL-3`, `SEP-105`).
   - `Math08-A-v3` 3-axis ancestor-minimum Pareto DAG with interval-uncertainty axis retention (`ALG-PARETO-4`, `SEP-106`, `SEP-131`).
   - Incidence-balanced cycle validation ($B^\top c = 0$, `SEP-130`) and component-anchored $L_2$ / Huber-IRLS Hodge free-energy decomposition refusing cross-component differences (`ALG-TCR-HODGE-2`, `SEP-110`).
   - Null-compatible Ville–Freedman anytime-valid sequential e-processes (`ALG-EPROC-1`, `SEP-112`, `SEP-135`), Kantorovich LP / Strassen atomic Fréchet–Hoeffding joint selectivity bounds (`ALG-FHJF-1`, `SEP-113`), Ensemble Moment LP Identification (`ALG-EMI-1`, `SEP-127`), Observation-Preserving Repair (`ALG-OPSR-1`, `SEP-126`), Multi-Stage Workflow Confluence (`ALG-WCA-1`, `SEP-133`), Resolution-Dependent Derivative Stability (`ALG-RDSS-1`, `SEP-128`, `SEP-129`), Schoenberg Euclidean Gram Auditing (`ALG-GRAM-1`, `SEP-114`), ABBA / Thue–Morse Drift Cancellation (`ALG-ABBA-1`, `SEP-116`), Closed-Loop Procrustes Holonomy (`ALG-HOLONOMY-1`, `SEP-117`), Temporal Aliasing (`ALG-TAWA-1`, `SEP-134`), and Claim Robustness Frontiers (`ALG-SCRF-1`).
4. **136 Executable Separation Rules (`SEP-001`..`SEP-136`)**, **38 Non-Promotional Crosswalk Bridges (`ENTER-MOL-GROK-CROSSWALK/1.0`)**, **24 `ENTER-MOL-ALGORITHM-CONTRACT/3.0` Specs**, and **Reassessed `EMC01-A`..`EMC06-C` Research Registry** (`BAR_INCREMENT = 0`, `transfer_status = "ANALOGY_DECLARED"`, `is_premise = False`).

## Quickstart & Verification

```bash
python3 -m pip install -e ".[api,dev]"

# Verify registry integrity, 136 separation rules, 51 algorithms, 38 Grok crosswalk entries & 0 AST traps
python3 -m entermol.cli.main verify-ledger --strict

# Inspect Enter Calculus Companion -> EnterMol crosswalk & standing governance locks
python3 -m entermol.cli.main grok-crosswalk

# Run exact noisy minimax recovery radius & offline 8-check TRACE 3.0 certificate replay
python3 -m entermol.cli.main noisy-recovery
python3 -m entermol.cli.main replay-certificate

# Run full regression, Λ7 mathematical property, and dual-mode pytest suites
python3 -m pytest tests/regression/ tests/lambda7/ -v
python3 -m pytest
python3 -O -m pytest
```
