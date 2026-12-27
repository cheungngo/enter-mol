# λ EnterMol v0.4.0 (`ENTER-MOL-Λ4`)

> **A CPU-first scientific molecular inference platform that predicts, quantifies what is observationally identifiable, recognizes when uncertainty calibration fails under domain shift, and demonstrates precisely what its evidence does and does not establish.**

[![Version](https://img.shields.io/badge/version-0.4.0-7c2d12)](pyproject.toml)
[![Codename](https://img.shields.io/badge/codename-ENTER--MOL--%CE%9B4-1c1917)](docs/architecture-lambda4.md)
[![Programme](https://img.shields.io/badge/programme-EC--2026%20%C2%B7%20EMOL04-3f6212)](registry/benchmark_runs/emol04_programme.yaml)
[![Separation Rules](https://img.shields.io/badge/separation_rules-SEP--001..068-7c2d12)](docs/scientific-methods/separation-rules.md)
[![BAR_INCREMENT](https://img.shields.io/badge/BAR__INCREMENT-0-1c1917)](packages/evidence/verification/problem_ledger.py)

Inspired by **Enter Calculus Companion (`https://enter.grok.me/`)** and bridging `enter-mol` × `enter-genomics` × `enter-conjectures`, **EnterMol v0.4.0 (`ENTER-MOL-Λ4`)** upgrades `v0.2.0` (`ENTER-MOL-Λ2`) and reconciles all 18 empirical audit findings from the 27-study `EMOL03` suite (`EMOL03_R2`) into executable mathematical types, loss-matched identifiability certificates, shift-aware conformal calibration, dependency-aware evidence graphs, and a **550+ dual-mode verification suite**.

## What Is New in v0.4.0 (`ENTER-MOL-Λ4`)

1. **Typed 12-State `LiftedV2[T]`, `Observation` & `ScientificEstimate` (`packages/core/`)**:
   - Distinguishes `OBSERVED`, `ESTIMATED`, `DERIVED`, `INTERVAL`, `CENSORED`, `DISTRIBUTION`, `MISSING`, `NOT_APPLICABLE`, `INCOMPATIBLE`, `RESTRICTED`, `CONTRADICTED`, and `ABSTAINED`.
   - Reverses inequality directions and preserves open/closed endpoint inclusivity under strictly decreasing transforms (`Kd > 10,000 nM` $\mapsto$ `pKd < 5.0`).
   - Orthogonal **Hardware-Honest Execution Levels (`H0..H5`)** and **Reproducibility Levels (`R0..R6`)**.
2. **Structural Identifiability Engine 2.0 (`packages/identifiability/`)**:
   - Linear-time $O(n)$ streaming Welford empirical fibre bounds matched to the active loss functional: minimax $B_\infty(\phi)$, squared-error RMSE $\sqrt{B_2^2(\phi)}$, absolute-error MAE $B_1(\phi)$, $0\text{--}1$ classification error $B_{01}(\phi)$, exact interval/censored piecewise-quadratic bounds, and multiscale $R_0 \dots R_6$ singleton-inflation detection (`population_guarantee = False`).
3. **Shift-Aware Calibration 2.0 & Censored Statistical Inference (`packages/calibration/`, `packages/statistics/`)**:
   - Split, Mondrian class-conditional, group-conditional worst-stratum deficit $D_{\max}$ (registering the `EMOL03vQ` `90.00% -> 73.54%` scaffold-shift deficit of `16.46 pp` as a blocking gate), Tibshirani covariate-shift weighted conformal with Kish $n_{\mathrm{eff}}$, risk–coverage curves, and typed selective abstention.
   - Interval/censored Gaussian L-BFGS-B MLE, exact $2^n$ sign-flip permutation enumeration ($2^8 = 256$, $p = 1/256 = 0.00390625$ on MoleculeACE 8 targets), BH-FDR / Holm-FWER, TOST equivalence, and cluster bootstrap.
4. **Generalization Auditor 3.0, Structural Witnesses & Thermodynamic Coupling (`packages/benchmarks/`, `packages/structure/`, `packages/physics/`)**:
   - 8-axis `NoveltyProfile` (`similarity != memorization`), bipartite exposure graphs, 2D cold-ligand × cold-target matrix, 100% denominator accounting (`EMOL03vA` `2,815 + 211 = 3,026`), alignment witness $D_{\mathrm{align}}$, and Chodera enthalpy–entropy algebraic coupling null-model audit (`EMOL03vI` row-1 residual `-0.100143`).
5. **Dependency-Aware MEC 2.0, Verdict Engine (`E0..E7`), Transportability & Robust Pareto 3.0 (`packages/evidence/`, `packages/transport/`, `packages/credibility/`)**:
   - 15 typed lineage relations (`SUPERSEDES != REQUIRES`), effective independent evidence $n_{\mathrm{eff}} = (\sum w)^2 / (\mathbf{w}^\top R \mathbf{w})$, minimal-premise extraction $P_{\min}(C)$, zero-variance Pareto axis quarantine (`tractability = 1.0`, $\operatorname{Var}=0$), hard 5-gate pre-filtering, interval dominance, $B$-resample stability $P_{\mathrm{frontier}}(x)$, 9 genomic/OpenFDA FAERS (`role_cod == 'PS'`) boundaries, and lineage-discounted $\operatorname{VOI}_c(e)$.
6. **68 Executable Separation Rules (`SEP-001`..`SEP-068`) & 12-Mode Companion 4.0**:
   - Reconciles `SEP-001`..`SEP-040` with `SEP-041`..`SEP-068`.
   - Expands Companion modes to `Grounded`, `Develop`, `Plain`, `Compare`, `Review`, `Audit`, `Identify`, `Challenge`, `Calibrate`, `Transport`, `Reproduce`, and `Prioritize Evidence`, plus the 8-facet **Claim Challenge** inspector (`/api/v2/claims/{id}/challenge` & `entermol claim-challenge`).

## Quickstart & Dual-Mode Verification

```bash
python3 -m pip install -e ".[api,dev]"

# Strict registry, 68 separation rules, EMOL03_R2 reconciliation & 0 AST traps
entermol verify-ledger --strict
entermol reconcile-emol03
entermol claim-challenge CLAIM-0101
entermol ask "Does EMOL03 establish that EnterMol can reliably predict toxicity on unseen molecular scaffolds?" --mode calibrate

# Dual-mode 550+ scientific test suite (standard & optimized bytecode)
python3 -m pytest
python3 -O -m pytest
```

## Standing Epistemic Locks

- **`BAR_INCREMENT = 0`**: Proposals, pilot formulas, bridge evaluations, and retrospective benchmark separability never increment standing open-problem bars.
- **`automatic_resolution = False`**: Conflicting measurements and cross-paper disagreements remain explicitly visible until a registered experimental or methodological resolution witness is supplied.
- **Zero Silent Coercion**: AST-enforced across `packages/`, `adapters/`, and `apps/` (zero runtime `assert` gates, zero `nan_to_num`, zero missing-to-zero defaults).
