"""M32 (`enter_trial`) — ClinicalTrials.gov deduplication, endpoint-switching detector & negative-result ledger (`SEP-058`)."""
from __future__ import annotations


def audit_clinical_trial_portfolio(trials: list[dict[str, object]]) -> dict[str, object]:
    seen_nct: set[str] = set()
    unique_trials: list[dict[str, object]] = []
    duplicate_ncts: list[str] = []
    for tr in trials:
        nct = str(tr.get("nct_id", "")).strip()
        if nct in seen_nct:
            duplicate_ncts.append(nct)
            continue
        seen_nct.add(nct)
        unique_trials.append(tr)

    endpoint_switched = [
        str(t.get("nct_id"))
        for t in unique_trials
        if t.get("registered_primary_endpoint") != t.get("reported_primary_endpoint")
    ]
    negative_trials = [str(t.get("nct_id")) for t in unique_trials if t.get("primary_outcome_met") is False]
    positive_trials = [str(t.get("nct_id")) for t in unique_trials if t.get("primary_outcome_met") is True]

    return {
        "unique_trial_count": len(unique_trials),
        "duplicate_nct_records_removed": duplicate_ncts,
        "primary_endpoint_discrepancies": endpoint_switched,
        "positive_primary_outcome_trials": positive_trials,
        "negative_or_terminated_trials": negative_trials,
        "trial_count_establishes_efficacy": False,
        "applicable_rules": ["SEP-058"],
    }
