"""EMC-XI & EMC-XII / Algorithms H & J — Enter Molecular Closure Deficit (EMCD, `SEP-080`)
and Enter Molecular Counterexample Engine (EMCE, Section 18).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from entermol.core.schemas.lifted import EpistemicInvariantError

VALID_PREMISE_STATES = frozenset({"verified", "missing", "contradicted", "incompatible"})


@dataclass(frozen=True)
class PremiseCheckItem:
    premise_id: str
    state: str  # "verified" | "missing" | "contradicted" | "incompatible"
    weight: float = 1.0
    note: str = ""

    def __post_init__(self) -> None:
        if self.state not in VALID_PREMISE_STATES:
            raise EpistemicInvariantError(f"Invalid premise state {self.state!r} on {self.premise_id!r}.")
        if self.weight <= 0.0:
            raise EpistemicInvariantError(f"Premise weight must be > 0 on {self.premise_id!r}.")


def evaluate_closure_deficit(claim_id: str, premises: list[PremiseCheckItem]) -> dict[str, object]:
    """Algorithm H (EMCD): Closed(C) = AND_i [v(p_i) == verified]; D(C) never overrides Closed(C)."""
    if not premises:
        raise EpistemicInvariantError("evaluate_closure_deficit requires >= 1 required premise.")
    counts = {st: sum(1 for p in premises if p.state == st) for st in VALID_PREMISE_STATES}
    strict_closed = counts["verified"] == len(premises)
    total_w = sum(p.weight for p in premises)
    unresolved_w = sum(p.weight for p in premises if p.state != "verified")
    completion_frac = counts["verified"] / float(len(premises))

    return {
        "algorithm": "EMCD",
        "emc_branch": "EMC-XII",
        "claim": claim_id,
        "required_premises": len(premises),
        "verified": counts["verified"],
        "missing": counts["missing"],
        "contradicted": counts["contradicted"],
        "incompatible": counts["incompatible"],
        "completion_fraction": round(completion_frac, 4),
        "weighted_closure_deficit": round(unresolved_w, 6),
        "normalized_closure_deficit": round(unresolved_w / total_w, 6),
        "closed": strict_closed,
        "applicable_rules": [] if strict_closed else ["SEP-080"],
        "bar_increment": 0,
    }


@dataclass(frozen=True)
class RegisteredCounterexampleWitness:
    witness_id: str
    target_claim_pattern: str
    domain_entity: str
    observed_facts: dict[str, object]
    refuted_universal_assertion: str
    applicable_rule: str
    source_study_id: str


BUILT_IN_COUNTEREXAMPLES: tuple[RegisteredCounterexampleWitness, ...] = (
    RegisteredCounterexampleWitness(
        witness_id="CE-CLIFF-CHEMBL204",
        target_claim_pattern="Higher fingerprint similarity always implies similar activity",
        domain_entity="CHEMBL204_Ki activity-cliff MMP pairs",
        observed_facts={"tanimoto_2d": 0.92, "delta_pKi": 2.45, "cliff_rmse": 0.9768, "non_cliff_rmse": 0.6745},
        refuted_universal_assertion="High 2D Tanimoto similarity guarantees small potency change.",
        applicable_rule="SEP-004",
        source_study_id="EMOL03vE",
    ),
    RegisteredCounterexampleWitness(
        witness_id="CE-SHIFT-EMOL03VQ",
        target_claim_pattern="Nominal conformal coverage persists under scaffold shift",
        domain_entity="EMOL03vQ unseen-scaffold toxicity cohort",
        observed_facts={"auroc": 0.9019, "nominal_coverage": 0.9000, "empirical_coverage": 0.7354, "deficit": 0.1646},
        refuted_universal_assertion="Exchangeable split-conformal coverage persists unconditionally under scaffold shift.",
        applicable_rule="SEP-050",
        source_study_id="EMOL03vQ",
    ),
    RegisteredCounterexampleWitness(
        witness_id="CE-SINGLETON-OVERFIT",
        target_claim_pattern="More structural information always improves fitted-model accuracy",
        domain_entity="3D conformer coordinate singleton fibres",
        observed_facts={"empirical_fibre_rmse_bound": 0.0, "singleton_fraction": 1.0, "heldout_rmse_degradation": 0.18},
        refuted_universal_assertion="Zero empirical fibre collision bound guarantees lower out-of-sample error.",
        applicable_rule="SEP-049",
        source_study_id="EMOL04vD",
    ),
    RegisteredCounterexampleWitness(
        witness_id="CE-BULK-VS-SINGLECELL",
        target_claim_pattern="Bulk expression predicts cell-type-specific expression",
        domain_entity="Cortex bulk RNA-seq vs snRNA-seq cell types",
        observed_facts={"bulk_log2fc": 0.04, "microglia_log2fc": 1.42, "neuron_log2fc": -0.61},
        refuted_universal_assertion="Bulk tissue expression change recovers cell-type-specific directionality.",
        applicable_rule="SEP-032",
        source_study_id="EMOL03vP",
    ),
    RegisteredCounterexampleWitness(
        witness_id="CE-ALERT-NONTOXIC",
        target_claim_pattern="A structural alert determines measured toxicity",
        domain_entity="Approved therapeutic carrying structural alert motif without DILI",
        observed_facts={"structural_alert_present": True, "measured_dili_positive": False},
        refuted_universal_assertion="Presence of a 2D structural alert suffices to establish measured toxicity.",
        applicable_rule="SEP-055",
        source_study_id="EMOL03vO",
    ),
    RegisteredCounterexampleWitness(
        witness_id="CE-SHARED-LINEAGE-25",
        target_claim_pattern="Additional publications always increase independent evidence",
        domain_entity="25 shared-lineage study pairs on overlapping ChEMBL/PDB corpora",
        observed_facts={"supporting_analyses": 3, "distinct_dataset_families": 1, "independent_replications": 0},
        refuted_universal_assertion="Three analyses on the same underlying dataset constitute three independent replications.",
        applicable_rule="SEP-061",
        source_study_id="EMOL03vY",
    ),
    RegisteredCounterexampleWitness(
        witness_id="CE-PARETO-CONST-AXIS",
        target_claim_pattern="A higher Pareto score establishes scientific superiority",
        domain_entity="EMOL03vU target frontier with tractability = 1.0 (Var = 0)",
        observed_facts={"tractability_variance": 0.0, "interval_overlap": True, "clinical_readiness_eligible": 0},
        refuted_universal_assertion="Deterministic point-estimate Pareto membership establishes validated superiority.",
        applicable_rule="SEP-060",
        source_study_id="EMOL03vU",
    ),
)


def find_counterexamples(
    records: list[dict[str, object]],
    in_domain_fn: Callable[[dict[str, object]], bool],
    predicate_fn: Callable[[dict[str, object]], bool],
) -> dict[str, object]:
    """Algorithm J (EMCE): Search finite domain D for witnesses x in D satisfying not P(x)."""
    in_dom = [r for r in records if in_domain_fn(r)]
    violators = [r for r in in_dom if not predicate_fn(r)]
    return {
        "algorithm": "EMCE",
        "emc_branch": "EMC-XI",
        "domain_size": len(in_dom),
        "counterexample_count": len(violators),
        "universal_claim_refuted_on_sample": len(violators) > 0,
        "counterexamples": violators,
    }


def minimize_counterexample(
    failing_subset: list[str],
    still_fails_fn: Callable[[list[str]], bool],
) -> list[str]:
    """Delta-debugging 1-minimal counterexample reducer: remove any element not needed to trigger failure."""
    if not failing_subset or not still_fails_fn(failing_subset):
        raise EpistemicInvariantError("minimize_counterexample requires an initially failing non-empty subset.")
    current = list(failing_subset)
    idx = 0
    while idx < len(current):
        candidate = current[:idx] + current[idx + 1 :]
        if candidate and still_fails_fn(candidate):
            current = candidate
        else:
            idx += 1
    return current


def challenge_universal_statement(query: str) -> list[dict[str, object]]:
    """Match a proposed universal scientific statement against registered counterexample witnesses."""
    ql = query.lower()
    matched: list[dict[str, object]] = []
    for w in BUILT_IN_COUNTEREXAMPLES:
        tokens = [tok for tok in w.target_claim_pattern.lower().split() if len(tok) >= 5]
        if any(tok in ql for tok in tokens) or w.source_study_id.lower() in ql:
            matched.append(
                {
                    "witness_id": w.witness_id,
                    "target_claim_pattern": w.target_claim_pattern,
                    "domain_entity": w.domain_entity,
                    "observed_facts": w.observed_facts,
                    "refuted_universal_assertion": w.refuted_universal_assertion,
                    "applicable_rule": w.applicable_rule,
                    "source_study_id": w.source_study_id,
                }
            )
    return matched or [
        {
            "witness_id": w.witness_id,
            "target_claim_pattern": w.target_claim_pattern,
            "applicable_rule": w.applicable_rule,
            "source_study_id": w.source_study_id,
        }
        for w in BUILT_IN_COUNTEREXAMPLES[:3]
    ]
