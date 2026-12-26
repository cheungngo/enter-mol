# Contributing to EnterMol

EnterMol is an evidence-grounded scientific operating system for computational chemistry and molecular intelligence. Contributions must uphold EnterMol's epistemic and engineering invariants:

1. **Evidence Registration Before Assertion**: Every model benchmark, experimental measurement, or comparative claim added to `registry/` must link to a versioned `PublicationRecord`, `DatasetRecord`, or immutable `RunManifest` with explicit passage locations and SHA-256 digests where available.
2. **Typed Missingness (`Lifted.missing != 0.0`)**: Never coerce missing experimental measurements, uncomputed applicability domains, or failed poses to `0.0` or drop failed predictions silently from benchmark denominators.
3. **Ten Separation Rules (`SEP-001`..`SEP-010`)**: Keep model confidence (`pLDDT`, `ipTM`), binding probabilities, continuous affinity estimates, PoseBusters physical validity, MD simulation retention, LLM explanations, and experimental measurements explicitly separated.
4. **Non-Promotional Conjectures (`BAR_INCREMENT = 0`)**: Exploratory proposals, `Develop`-mode plans, and `Emergence` bridges must carry `bar_increment = 0` and `premise_eligible = False`.
5. **Dual-Mode Python Verification**: Never rely on `assert` statements for runtime scientific invariants. Run both `python3 -m pytest` and `python3 -O -m pytest` plus `entermol verify-ledger` prior to opening a pull request.
