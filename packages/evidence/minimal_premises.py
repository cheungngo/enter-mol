"""Minimal-Premise Extraction P_min(C) and Premise-Removal Sensitivity S_i(C) (Section 12.4)."""
from __future__ import annotations

import itertools
from typing import Callable


def extract_minimal_premises(
    candidate_premises: list[str],
    entails_claim_fn: Callable[[frozenset[str]], bool],
    valuation_fn: Callable[[frozenset[str]], float] | None = None,
    exact_max_premises: int = 14,
) -> dict[str, object]:
    """Find smallest P' <= P such that P' |- C and compute single-premise removal drop S_i(C)."""
    full_set = frozenset(candidate_premises)
    val_fn = valuation_fn or (lambda s: 1.0 if entails_claim_fn(s) else 0.0)
    full_val = float(val_fn(full_set))

    if not entails_claim_fn(full_set):
        return {
            "entailed_by_full_premises": False,
            "minimal_premises": [],
            "redundant_premises": [],
            "critical_single_points_of_failure": [],
            "premise_sensitivities": {},
            "search_certificate": "NOT_ENTAILED",
        }

    ordered = sorted(full_set)
    n = len(ordered)

    if n <= exact_max_premises:
        minimal: list[str] = list(ordered)
        found = False
        for r in range(0, n + 1):
            for combo in itertools.combinations(ordered, r):
                if entails_claim_fn(frozenset(combo)):
                    minimal = list(combo)
                    found = True
                    break
            if found:
                break
        cert = "EXACT_MINIMAL_SUPPORT"
    else:
        # Deletion-filter 1-minimal support (clearly labelled approximate global minimum size)
        working = set(ordered)
        for p in ordered:
            trial = frozenset(working - {p})
            if entails_claim_fn(trial):
                working.remove(p)
        minimal = sorted(working)
        cert = "APPROXIMATE_DELETION_MINIMAL_SUPPORT"

    sensitivities: dict[str, float] = {}
    spof: list[str] = []
    for p in ordered:
        without_p = frozenset(full_set - {p})
        s_i = full_val - float(val_fn(without_p))
        sensitivities[p] = round(s_i, 6)
        if not entails_claim_fn(without_p):
            spof.append(p)

    redundant = [p for p in ordered if p not in set(minimal)]
    return {
        "entailed_by_full_premises": True,
        "minimal_premises": minimal,
        "minimal_size": len(minimal),
        "redundant_premises": redundant,
        "critical_single_points_of_failure": spof,
        "premise_sensitivities": sensitivities,
        "search_certificate": cert,
    }
