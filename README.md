# λ EnterMol `v0.9.0` (`ENTER-MOL-Λ6` · `EC-2026 · EMOL04–EMOL09`)

**Contract-Checked Typed Recovery, Ambiguity & Evidence Intelligence Platform for Molecular Science and Drug Discovery**

EnterMol (`v0.9.0`, release codename **`ENTER-MOL-Λ6`**) is a contract-checked computational molecular science and translational drug-discovery platform grounded on the epistemic discipline of **[Enter Calculus Companion (`enter.grok.me`)](https://enter.grok.me/)**:

> **A computation that cannot establish its conclusion returns a precise description of the missing premise or mathematical obstruction — it never manufactures a successful conclusion.**

## Tri-Repository Architecture

| Repository | Scientific Role |
|---|---|
| **`enter-genomics`** (11 packages) | What human genetic, single-cell, spatial, colocalization, MR, and TWAS evidence suggests |
| **`enter-mol`** (`v0.9.0` · `ENTER-MOL-Λ6`) | What molecular identities, assays, structures, ensembles, PK/PD exposure, safety tensors, and contract-checked models establish |
| **`enter-conjectures`** | Which scientific hypotheses and open problems remain supported, contradicted, or unresolved (`BAR_INCREMENT = 0`) |

## Key Advances in `v0.9.0` (`ENTER-MOL-Λ6` — Scientific Correctness & Evidence Integrity)

1. **Contract-Checked `TRACE` 2.0 (`entermol.calculus.trace` & `entermol.calculus.contracts`)**:
   - **Immutable Input Snapshot (`SEP-095`)**: Canonical SHA-256 `input_snapshot_digest` binds every audit stage and auto-invalidates stale caches if inputs change.
   - **Zero Silent Synthetic Fallback (`SEP-081`)**: `TRACE.problem()` raises `FileNotFoundError` on missing files; synthetic demonstrations use `TRACE.demo()` (`data_origin: "SYNTHETIC_FIXTURE"`, `research_use: "DEMONSTRATION_ONLY"`).
   - **Provenance-Tracked Calibration & Host/Identity Honesty (`SEP-082`–`SEP-085`, `SEP-093`, `SEP-094`)**: `observed_coverage` and split flags default to `None` (`UNEVALUATED`); supports typed `CoverageEvidence`; registry-verifies hosts; keeps unperformed audits `UNEVALUATED`; excludes censored records from point-valued fibres; rejects missing `rep_key` rows; and dispatches loss-matched bounds (`squared_error`, `rmse`, `absolute_error`, `minimax_error`, `classification_error`).
   - **Established Results & Open Obstructions (`SEP-100`)**: Every certificate separates `established_results` from structured `open_obstructions` under `ScientificStatus`.
2. **Mathematically Exact Enter Molecular Calculus (`packages/calculus/`, `ALG-007`–`ALG-020`)**:
   - **Full IEEE-754 Precision (`SEP-088`)**: Intermediate rounding is removed across `SIE 2.1`, `EMOC`, `MRD`, `EMRL`, `EMAB`, and `EMCD` so exact identities ($\Delta_{\mathrm{rec}} = 2/9$) hold to machine precision ($10^{-15}$).
   - **Nested-Only Pythagorean `MRD` & Partial-Order `EMRL/2.0` (`SEP-086`, `SEP-087`, `SEP-097`)**: Non-nested representations report `empirical_risk_contrast` with `empirical_recoverability_deficit = None` and `information_gain_g_k = None`; versioned `resolution_ladder_v1.yaml` (`EMRL/1.0`) and `resolution_ladder_v2.yaml` (`EMRL/2.0`) prevent `R1` ambiguity.
   - **Streaming vs Sorting `SIE 2.1` (`ALG-017`)**: Separates $O(n)$/$O(k)$ streaming Welford/minimax (`audit_fibres_streaming_l2_minimax`) from $O(n\log n)$/$O(n)$ exact-median MAE (`audit_fibres_exact_median`).
   - **Equal-Prior Bayes vs Minimax `EMAB` (`SEP-089`, `SEP-090`)** and **Non-Fallback Two-Stage `EMCE` + 1-Minimal Reducer (`SEP-091`, `SEP-092`, `SEP-098`, `SEP-099`)**.
3. **100 Executable Separation Rules (`SEP-001`..`SEP-100`)**, **36 Logical Scientific Modules (`M01`..`M36`)**, **32 Live-Verified Executable Equations**, **18 Registered `EMC01-A`..`EMC06-C` Manuscript Specs**, and **21 Companion Workspaces**.

## Quickstart & Verification

```bash
python3 -m pip install -e ".[api,dev]"

# Verify registry integrity, 100 separation rules, 9 Λ6 AlgorithmContracts, 32 executable equations & 0 AST traps
python3 -m entermol.cli.main verify-ledger --strict

# Inspect Λ6 AlgorithmContracts, ScientificStatus enum & enter.grok.me executable principles
python3 -m entermol.cli.main contracts

# Run explicit demonstration TRACE certificate (SYNTHETIC_FIXTURE / DEMONSTRATION_ONLY)
python3 -m entermol.cli.main trace --demo

# Run regression & full dual-mode pytest suites
python3 -m pytest tests/regression/ -v
python3 -m pytest
python3 -O -m pytest
```
