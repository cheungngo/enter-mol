# EnterMol v0.8.0 (`ENTER-MOL-Λ5` · `EC-2026 · EMOL04–EMOL08`) Architecture

## 1. Tri-Repository Scientific Positioning

| Repository | Scientific Role |
|---|---|
| `enter-genomics` (11 packages) | Biological, single-cell/spatial, and human statistical-genetic target evidence |
| `enter-mol` (`v0.8.0` · `ENTER-MOL-Λ5`) | Molecular measurements, physical ensembles, exposure/safety, and recovery bounds |
| `enter-conjectures` | Registered open problems (`BAR_INCREMENT = 0`) and non-promotional hypotheses |

Mathematical foundations draw directly on **Enter Calculus Companion (`https://enter.grok.me/`)** principles `Math01-A`, `Math01-B`, `Math02-A`, `Math02-B`, `Math02-C`, `Math03-A`, and `Math03-D`.

## 2. Enter Molecular Calculus (`packages/calculus/`) & Flagship `TRACE`

- **Observation Channels (`EMOC`) & Quotient Lattice (`MQL`)**: Partial-order molecular equivalence classes (`exact`, `stereochemical`, `tautomer`, `parent`, `connectivity`, `representation`) and deterministic compression risk monotonicity $R^*(Y \mid g(O)) \ge R^*(Y \mid O)$.
- **Recoverability Deficit (`MRD`) & 9-Rung Resolution Ladder (`EMRL`)**: Separates Pythagorean information loss $\Delta_{\mathrm{rec}}$ from finite-sample fitted-model error across `R0..R8`.
- **Ambiguity Bounds (`EMAB`), Invariance (`EMIT`), Noncommutativity (`EMNA`), Bottleneck (`EMIBA`), Resource Allocation (`EMRA`), Closure (`EMCD`) & Counterexamples (`EMCE`)**.
- **Flagship `TRACE` (`enter-mol-trace/1.0`)**: Maps $\mathfrak{P} = (X, O, Y, \Phi, H, L, \mathcal{D})$ to $\mathfrak{C} = (\hat{Y}, B, U, G, S, P, V)$ via a 10-step fluent Python, CLI, and REST v2 workflow.

## 3. 36 Logical Scientific Modules (`M01`..`M36`) & 18 Registered Manuscripts (`EMC01-A`..`EMC06-C`)

All 36 modules in `packages/namespaces.py` (`enter_identity` through `enter_companion`), 14 executable `EMC-*` equations in `registry/equations/emc_executable_formulas.yaml`, 18 manuscript specifications in `registry/manuscripts/emc_manuscripts_series.yaml`, and 80 separation rules (`SEP-001`..`SEP-080`) are cross-validated by `ScientificRegistry.verify_integrity(strict=True)`.
