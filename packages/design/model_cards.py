"""Registered generative binder & antibody research records distinguishing open weights from closed engines."""
from __future__ import annotations

from entermol.design.research_records import (
    GenerativeAvailabilitySpec,
    GenerativeDesignStudyRecord,
    GenerativeReportedOutcomesSpec,
    GenerativeVerificationSpec,
)

REGISTERED_GENERATIVE_STUDIES: dict[str, GenerativeDesignStudyRecord] = {
    "DESIGN-STUDY-BINDCRAFT": GenerativeDesignStudyRecord(
        id="DESIGN-STUDY-BINDCRAFT",
        model_id="MODEL-BINDCRAFT",
        model_name="BindCraft",
        checkpoint_revision="AF2-Multimer-5x-backprop-v1",
        availability=GenerativeAvailabilitySpec(
            public_documentation="AVAILABLE",
            source_code="OPEN_PERMISSIVE",
            weights="UNDER_REVIEW",
            hosted_service="NONE",
        ),
        reported_outcomes=GenerativeReportedOutcomesSpec(
            total_generated=None,
            total_evaluated=None,
            total_experimentally_assessed=12,
            experimental_outcomes=12,
            denominator_kind="TARGETS_WITH_AT_LEAST_ONE_HIT",
            endpoint="nanomolar_binder_hit_across_12_targets",
        ),
        verification=GenerativeVerificationSpec(author_reported=True, independently_reproduced=True),
        limitations=[
            "Per-target wet-lab hit percentages span 10% to 100% over computationally filtered candidates, not raw random seeds (SEP-022).",
            "Downstream commercial terms inherit AlphaFold2 and PyRosetta component restrictions (SEP-009).",
        ],
    ),
    "DESIGN-STUDY-BOLTZGEN": GenerativeDesignStudyRecord(
        id="DESIGN-STUDY-BOLTZGEN",
        model_id="MODEL-BOLTZGEN",
        model_name="BoltzGen",
        checkpoint_revision="2026-open-preview",
        availability=GenerativeAvailabilitySpec(
            public_documentation="AVAILABLE",
            source_code="OPEN_PERMISSIVE",
            weights="OPEN_PERMISSIVE",
            hosted_service="PUBLIC_WEB",
        ),
        reported_outcomes=GenerativeReportedOutcomesSpec(
            denominator_kind="UNSPECIFIED",
            endpoint="all_atom_binder_generation",
        ),
        verification=GenerativeVerificationSpec(author_reported=True, independently_reproduced=False),
        limitations=[
            "Refolding generated candidates in Chai-1 or Boltz-2 is computational concordance, not experimental proof (SEP-021).",
            "Prospective wet-lab denominator audit remains PENDING_SOURCE_VERIFICATION.",
        ],
    ),
    "DESIGN-STUDY-RFDIFFUSION3": GenerativeDesignStudyRecord(
        id="DESIGN-STUDY-RFDIFFUSION3",
        model_id="MODEL-RFDIFFUSION3",
        model_name="RFdiffusion3",
        checkpoint_revision="3.0.0",
        availability=GenerativeAvailabilitySpec(
            public_documentation="AVAILABLE",
            source_code="OPEN_PERMISSIVE",
            weights="OPEN_PERMISSIVE",
            hosted_service="NONE",
        ),
        reported_outcomes=GenerativeReportedOutcomesSpec(
            total_evaluated=41,
            denominator_kind="CATALYTIC_SCAFFOLDING_TASKS",
            endpoint="atomic_active_site_scaffolding",
        ),
        verification=GenerativeVerificationSpec(author_reported=True, independently_reproduced=False),
        limitations=["Wet-lab catalytic turnover k_cat/K_m validation required beyond geometric scaffolding (SEP-020)."],
    ),
    "DESIGN-STUDY-RFANTIBODY": GenerativeDesignStudyRecord(
        id="DESIGN-STUDY-RFANTIBODY",
        model_id="MODEL-RFANTIBODY",
        model_name="RFantibody",
        checkpoint_revision="1.0.0",
        availability=GenerativeAvailabilitySpec(
            public_documentation="AVAILABLE",
            source_code="OPEN_PERMISSIVE",
            weights="OPEN_PERMISSIVE",
            hosted_service="NONE",
        ),
        reported_outcomes=GenerativeReportedOutcomesSpec(
            denominator_kind="EXPERIMENTALLY_ASSESSED_DESIGNS",
            endpoint="de_novo_cdr_epitope_binding",
        ),
        verification=GenerativeVerificationSpec(author_reported=True, independently_reproduced=False),
        limitations=["Missing standardized cross-target denominator manifest across antibody campaigns (SEP-022)."],
    ),
    "DESIGN-STUDY-CHAI2": GenerativeDesignStudyRecord(
        id="DESIGN-STUDY-CHAI2",
        model_id="MODEL-CHAI-2",
        model_name="Chai-2",
        checkpoint_revision="enterprise_closed",
        availability=GenerativeAvailabilitySpec(
            public_documentation="PARTIAL",
            source_code="CLOSED",
            weights="ENTERPRISE_CLOSED",
            hosted_service="ENTERPRISE_CONTRACT",
        ),
        reported_outcomes=GenerativeReportedOutcomesSpec(
            denominator_kind="AUTHOR_SELECTED_TARGETS",
            endpoint="zero_shot_antibody_binding",
        ),
        verification=GenerativeVerificationSpec(author_reported=True, independently_reproduced=False),
        limitations=[
            "Public technical report does not include publicly downloadable checkpoint weights (SEP-023).",
            "Independent blinded replication unavailable without checkpoint access.",
        ],
    ),
    "DESIGN-STUDY-CHAI3": GenerativeDesignStudyRecord(
        id="DESIGN-STUDY-CHAI3",
        model_id="MODEL-CHAI-3",
        model_name="Chai-3",
        checkpoint_revision="enterprise_closed",
        availability=GenerativeAvailabilitySpec(
            public_documentation="PARTIAL",
            source_code="CLOSED",
            weights="ENTERPRISE_CLOSED",
            hosted_service="ENTERPRISE_CONTRACT",
        ),
        reported_outcomes=GenerativeReportedOutcomesSpec(
            denominator_kind="UNSPECIFIED",
            endpoint="multi_objective_biologics_design",
        ),
        verification=GenerativeVerificationSpec(author_reported=True, independently_reproduced=False),
        limitations=["Closed enterprise platform; capability claims held at PENDING_SOURCE_VERIFICATION (SEP-023)."],
    ),
    "DESIGN-STUDY-ISODDE": GenerativeDesignStudyRecord(
        id="DESIGN-STUDY-ISODDE",
        model_id="MODEL-ISODDE",
        model_name="Isomorphic Labs Drug Design Engine (IsoDDE)",
        checkpoint_revision="2026-02-closed",
        availability=GenerativeAvailabilitySpec(
            public_documentation="PARTIAL",
            source_code="CLOSED",
            weights="UNAVAILABLE",
            hosted_service="ENTERPRISE_CONTRACT",
        ),
        reported_outcomes=GenerativeReportedOutcomesSpec(
            denominator_kind="UNSPECIFIED",
            endpoint="small_molecule_and_biologics_design",
        ),
        verification=GenerativeVerificationSpec(author_reported=True, independently_reproduced=False),
        limitations=["No public code, weights, or training cutoff manifest; external reproduction impossible (SEP-023, SEP-034)."],
    ),
}
