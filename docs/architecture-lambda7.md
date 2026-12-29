# EnterMol `v1.0.0` (`ENTER-MOL-Λ7`) Architecture & Mathematical Specification

## 1. Scientific Identity of `ENTER-MOL-Λ7`

`ENTER-MOL-Λ7` advances EnterMol from observational collision auditing (`Λ6`) to a complete **molecular identifiability, minimax noisy recovery, evidence sufficiency, quantitative stability, and constructive scientific obstruction platform**.

Every applicable inference separates six distinct scientific regimes:

1. **Stably recoverable**: $\ker O \subseteq \ker Q$ and $\delta \|Q O^+\|_2 \le \epsilon_{\mathrm{target}}$.
2. **Identifiable but noise-unstable**: $\ker O \subseteq \ker Q$, yet measurement uncertainty $\delta$ amplifies error past $\epsilon_{\mathrm{target}}$ (`Em07-B`, `SEP-121`).
3. **Partially identifiable**: Target expectations or selectivities are bounded within a non-degenerate LP / Fréchet–Hoeffding / Manski interval `[L, U]` (`ALG-CENS-2`, `ALG-FHJF-1`, `ALG-EMI-1`).
4. **Constructively non-identifiable**: Explicit admissible witness pairs $(x_+, x_-)$ satisfy $O x_+ = O x_-$ while $Q x_+ \ne Q x_-$ (`ALG-NIW-1`, `SEP-122`).
5. **Resolvable via minimum missing supply**: An exact MILP set-cover identifies the minimum-cost subset of candidate assays that separates all target-distinct pairs (`ALG-MSEC-1`, `Res-Supply-A`).
6. **Unresolvable by available instruments**: At least one target-distinct pair collides across every declared observation source (`AVAILABLE_EVIDENCE_CANNOT_SEPARATE_TARGET`, `SEP-124`).

## 2. Package & Registry Architecture

- **`entermol.identifiability`**: `noisy_recovery` (`ALG-NRR-1`), `nuisance_projection` (`ALG-NPTO-1`), `witness_generator` (`ALG-NIW-1`), `bias_noise_frontier` (`ALG-BNF-1`), `frechet_joint_fibre` (`ALG-FHJF-1`), `lightcone_depth` (`ALG-GNN-CONE-1`), and $O(k \log k)$ `interval_bounds` (`ALG-CENS-2`).
- **`entermol.calculus`**: `trace` (`TRACE 3.0` multi-ledger & claim-specific verdicts), `recovery` (join-lattice `MRD 2.1`, `Em12-B` Fannes–Audenaert–Petz, linear operator recoverability), `observations` (`EMOC 2.1` stochastic cascade & deletion conditioning), `ambiguity` (`EMAB 2.1` prior-weighted Helstrom, Assouad, lineage trees, unbinned KS/$W_1$), `observation_preserving_repair` (`ALG-OPSR-1`), `resolution_stability` (`ALG-RDSS-1`), `workflow_confluence` (`ALG-WCA-1`), and `diagnostic_synthesis` (`ALG-TRACE-SYNTH-1`).
- **`entermol.evidence`**: `minimum_supply` (`ALG-MSEC-1`), `joint_nullspace` (`ALG-JEND-1`), `claim_robustness` (`ALG-SCRF-1`), `information_value` (`ALG-VOI-2` non-submodular-aware Schur Fisher design & obstruction-aware ranking), and `claims.separation` (`SEP-001`..`SEP-136`).
- **`entermol.ensembles`**: `state_quotient` (`MSQ 2.0`) and `moment_identification` (`ALG-EMI-1`).
- **`entermol.statistics`**: `censored` (Turnbull NPMLE & Gaussian MLE), `eprocess` / `sequential_validity` (`ALG-EPROC-1` null-compatible Ville–Freedman supermartingales), and `temporal_aliasing` (`ALG-TAWA-1`).
- **`entermol.verification`**: `certificate_replay` (8-check air-gapped replay), `theorem_scope` (non-promotional analogy transfer & non-total-order verification provenance), and `dimensional_consistency` (`EMC04-A` variance vs $k_B T$ unit enforcement).
- **`registry/`**: `bridges/grok_manuscript_crosswalk.yaml` (`ENTER-MOL-GROK-CROSSWALK/1.0`), `contracts/lambda7_algorithm_contracts.yaml` (`ENTER-MOL-ALGORITHM-CONTRACT/3.0`), and `mathematical_assumptions/{recovery_models,noise_models,regularity_models}.yaml`.

## 3. Standing Non-Promotional Governance Locks

All `38` Companion crosswalk bridges and `51` registered algorithms enforce:

```yaml
bar_increment: 0
transfer_status: ANALOGY_DECLARED
is_premise: false
wired: false
declared_path: null
host_c_created: false
formal_lean_kernel_compiled: false
```
