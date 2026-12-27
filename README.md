# λ EnterMol `v0.8.0` (`ENTER-MOL-Λ5` · `EC-2026 · EMOL04–EMOL08`)

**Typed Recovery, Ambiguity & Evidence Intelligence Platform for Molecular Science and Drug Discovery**

EnterMol (`v0.8.0`, release codename **`ENTER-MOL-Λ5`**) is an identifiability-aware, uncertainty-calibrated computational molecular science and translational drug-discovery platform inspired by **[Enter Calculus Companion (`enter.grok.me`)](https://enter.grok.me/)**. Rather than asking only *what a model predicts*, EnterMol determines **which scientific quantities are recoverable from the observations, what information was discarded by standardization or representation compression, whether heterogeneous assay networks are connected, where conformal coverage degrades under chemical-space shift, and which counterexamples or unresolved premises block over-interpretation**.

## Tri-Repository Architecture

| Repository | Scientific Role |
|---|---|
| **`enter-genomics`** (11 packages) | What human genetic, single-cell, spatial, colocalization, MR, and TWAS evidence suggests |
| **`enter-mol`** (`v0.8.0` · `ENTER-MOL-Λ5`) | What molecular identities, assays, structures, ensembles, PK/PD exposure, safety tensors, and computational models establish |
| **`enter-conjectures`** | Which scientific hypotheses and open problems remain supported, contradicted, or unresolved (`BAR_INCREMENT = 0`) |

## Core Λ4 / Λ5 Capabilities

1. **Flagship `TRACE` Unified Inference Engine (`entermol.calculus.trace`, schema `enter-mol-trace/1.0`)**:
   Evaluates $\mathfrak{P} = (X, O, Y, \Phi, H, L, \mathcal{D}) \mapsto \mathfrak{C} = (\hat{Y}, B, U, G, S, P, V)$ across 10 chained steps (`audit_identity` $\to$ `audit_measurement` $\to$ `audit_comparability` $\to$ `identify_fibres` $\to$ `estimate_recovery_bounds` $\to$ `audit_distribution_shift` $\to$ `evaluate_calibration` $\to$ `find_counterexamples` $\to$ `check_premises` $\to$ `certificate`).
2. **Enter Molecular Calculus (`packages/calculus/`, `EMC-I`..`EMC-XII`)**:
   - **`EMOC` & `MQL`**: Observation channels & partial-order Molecular Quotient Lattice (`exact`, `stereochemical`, `tautomer`, `parent`, `connectivity`, `representation`).
   - **`MRD` & `EMRL`**: Pythagorean recoverability deficit $\Delta_{\mathrm{rec}}$ separated from finite-sample fitted-model error across the 9-rung Resolution Ladder (`R0..R8`).
   - **`EMAB`, `EMIT` & `EMNA`**: Total-variation / Hellinger minimax hypothesis bounds (`Math02-B`/`Math02-C`), scalar invariance vs $SO(3)$ force equivariance (`Math01-A`), and workflow operator commutators $[T_a, T_b]_d(x)$ (`SEP-079`).
   - **`EMIBA`, `EMRA`, `EMCD` & `EMCE`**: Multi-estimator information bottleneck disagreement audit, redundancy-discounted CPU resource allocation (`Math03-A`), strict Boolean premise closure vs weighted deficit (`SEP-080`), and delta-debugging scientific counterexample minimization.
3. **36 Logical Scientific Modules (`M01`..`M36`, `entermol.namespaces`)**:
   Spanning standardization (`M01`), asymmetric multiscale chemical-space coverage & TwoNN dimension (`M02`), molecular difference calculus `MDC`, activity-cliff cause decomposition `ACDE` & LE/LipE size-bias auditing (`M03`–`M05`), interval selectivity `POSC` (`M06`), 12-endpoint `AHA` & bipartite Assay Connectivity Certificates (`M07`), 4PL profile-likelihood response fibres `PRF` (`M08`), `TCR` weighted graph Hodge cycle decomposition & Bhatia–Davis state-quotient `MSQ` (`M09`–`M13`), pH $\log D$ / $f_u$ error magnification / NCA / hysteresis / flip-flop oral Bateman `EER` (`M14`–`M18`), CYP phenoconversion / CPIC PGx / $10\times 6$ `SETT` safety tensor / PS-only FAERS disproportionality (`M19`–`M22`), 11-package `enter-genomics` `GPBC` target bridges & typed `MCG` network composition (`M23`–`M26`), 11-modality `MCES` contracts (`M27`), and natural products, synthesis, formulation, translation, clinical, FTO-guarded patent landscape, VOI economics, study power, and the 21-workspace Companion (`M28`–`M36`).
4. **Executable Formula Registry & 18 Registered Manuscripts (`EMC01-A`..`EMC06-C`)**:
   Every `EMC-*` equation in `registry/equations/emc_executable_formulas.yaml` resolves to a live tested Python callable with explicit `requirements` and `does_not_establish` boundaries.
5. **Standing Epistemic Guardrails**:
   80 executable separation rules (`SEP-001`..`SEP-080`), `BAR_INCREMENT = 0`, `automatic_resolution = False`, zero runtime `assert` statements in production packages (`python3 -O` safe), and zero silent zero-imputation traps.

## Quickstart & Verification

```bash
# Editable install
python3 -m pip install -e ".[api,dev]"

# Verify registry integrity, 80 separation rules, executable EMC-* formulas & zero AST traps
python3 -m entermol.cli.main verify-ledger --strict

# Emit a flagship TRACE scientific certificate (enter-mol-trace/1.0)
python3 -m entermol.cli.main trace

# Audit scalar invariance & SO(3) force equivariance against registry/invariance.yaml
python3 -m entermol.cli.main invariance audit --contract registry/invariance.yaml

# Run full test suite in both standard and optimized (-O) Python modes
python3 -m pytest
python3 -O -m pytest
```
