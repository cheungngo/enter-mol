"""`NEW-22` (`ALG-WCA-1`) — Multi-Stage Workflow Confluence Auditor (`X-Residual-B`, `SEP-079`, `SEP-133`).

Evaluates multi-stage preprocessing workflow ambiguity diameter D_G(x) = max_{pi, sigma in L(G)} d(T_pi(x), T_sigma(x))
across admissible topological orderings L(G) of a dependency DAG G, distinguishing complete enumeration on
bounded workflows from explicitly labeled sampled diagnostics on large combinatorially branching DAGs.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, TypeVar
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError

S = TypeVar("S")


def audit_workflow_confluence(
    operations: dict[str, Callable[[S], S]],
    dependency_edges: list[tuple[str, str]],
    initial_state: S,
    discrepancy_fn: Callable[[S, S], float],
    equivalence_tolerance: float = 1e-9,
    max_exact_orderings: int = 120,
    sampled_orderings_when_large: int = 48,
    seed: int = 42,
) -> dict[str, object]:
    """Audit output confluence across admissible topological linearizations of a multi-stage workflow DAG."""
    if len(operations) < 2:
        raise EpistemicInvariantError("audit_workflow_confluence requires >= 2 named workflow operations.")
    if not math.isfinite(equivalence_tolerance) or equivalence_tolerance < 0.0:
        raise EpistemicInvariantError("equivalence_tolerance must be finite and >= 0.")
    if isinstance(max_exact_orderings, bool) or max_exact_orderings < 2:
        raise EpistemicInvariantError("max_exact_orderings must be an integer >= 2.")

    op_names = sorted(operations.keys())
    adj: dict[str, list[str]] = {k: [] for k in op_names}
    indeg: dict[str, int] = {k: 0 for k in op_names}
    for u, v in dependency_edges:
        if u not in operations or v not in operations:
            raise EpistemicInvariantError(f"Dependency edge ({u!r}, {v!r}) references unknown operation.")
        if v not in adj[u]:
            adj[u].append(v)
            indeg[v] += 1

    # Verify DAG acyclicity first
    work_deg = dict(indeg)
    ready0 = [k for k in op_names if work_deg[k] == 0]
    visited = 0
    q_chk = list(ready0)
    while q_chk:
        curr = q_chk.pop()
        visited += 1
        for nxt in adj[curr]:
            work_deg[nxt] -= 1
            if work_deg[nxt] == 0:
                q_chk.append(nxt)
    if visited != len(op_names):
        raise EpistemicInvariantError("Cycle detected in workflow dependency DAG (ALG-WCA-1).")

    # Backtracking enumeration up to max_exact_orderings + 1 to detect overflow cleanly
    enumerated: list[list[str]] = []
    cur_deg = dict(indeg)
    used: set[str] = set()
    cur_path: list[str] = []
    capped = False

    def _backtrack() -> None:
        nonlocal capped
        if capped:
            return
        if len(cur_path) == len(op_names):
            enumerated.append(list(cur_path))
            if len(enumerated) > max_exact_orderings:
                capped = True
            return
        avail = [k for k in op_names if k not in used and cur_deg[k] == 0]
        for choice in avail:
            used.add(choice)
            cur_path.append(choice)
            for nxt in adj[choice]:
                cur_deg[nxt] -= 1
            _backtrack()
            for nxt in adj[choice]:
                cur_deg[nxt] += 1
            cur_path.pop()
            used.remove(choice)
            if capped:
                return

    _backtrack()

    if not capped:
        orders_to_eval = enumerated
        admissible_total: int | None = len(enumerated)
        mode = "EXACT_TOPOLOGICAL_ENUMERATION"
    else:
        rng = np.random.default_rng(seed)
        sampled_set: set[tuple[str, ...]] = {tuple(enumerated[0]), tuple(enumerated[-1])}
        for _ in range(sampled_orderings_when_large * 4):
            if len(sampled_set) >= sampled_orderings_when_large:
                break
            d_loc = dict(indeg)
            u_loc: set[str] = set()
            path_loc: list[str] = []
            for _step in range(len(op_names)):
                av = [k for k in op_names if k not in u_loc and d_loc[k] == 0]
                pick = av[int(rng.integers(0, len(av)))]
                u_loc.add(pick)
                path_loc.append(pick)
                for nxt in adj[pick]:
                    d_loc[nxt] -= 1
            sampled_set.add(tuple(path_loc))
        orders_to_eval = [list(t) for t in sorted(sampled_set)]
        admissible_total = None
        mode = "SAMPLED_TOPOLOGICAL_DIAGNOSTIC"

    outputs: list[S] = []
    for order in orders_to_eval:
        st = copy.deepcopy(initial_state)
        for op_key in order:
            st = operations[op_key](st)
        outputs.append(st)

    m_eval = len(orders_to_eval)
    max_disc = 0.0
    worst_pair: tuple[int, int] | None = None
    class_reps: list[S] = []

    for i in range(m_eval):
        matched_cls = False
        for rep in class_reps:
            if float(discrepancy_fn(outputs[i], rep)) <= equivalence_tolerance:
                matched_cls = True
                break
        if not matched_cls:
            class_reps.append(outputs[i])
        for j in range(i + 1, m_eval):
            d_ij = float(discrepancy_fn(outputs[i], outputs[j]))
            if not math.isfinite(d_ij) or d_ij < 0.0:
                raise EpistemicInvariantError("discrepancy_fn must return a finite non-negative float.")
            if d_ij > max_disc:
                max_disc = d_ij
                worst_pair = (i, j)

    pointwise_confluent = len(class_reps) <= 1 and max_disc <= equivalence_tolerance
    counterexamples = (
        [orders_to_eval[worst_pair[0]], orders_to_eval[worst_pair[1]]]
        if (not pointwise_confluent and worst_pair is not None)
        else []
    )

    return {
        "algorithm_id": "ALG-WCA-1",
        "execution_mode": mode,
        "admissible_orders": admissible_total,
        "evaluated_orders": m_eval,
        "distinct_output_classes": len(class_reps),
        "maximum_discrepancy": max_disc,
        "pointwise_confluent_on_evaluated_orders": pointwise_confluent,
        "universal_confluence_proved": False,
        "counterexample_orders": counterexamples,
        "scientific_status": (
            ("CONDITIONAL" if mode == "EXACT_TOPOLOGICAL_ENUMERATION" else "PARTIAL")
            if pointwise_confluent
            else "PARTIAL"
        ),
        "source_sheet": "X-Residual-B",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-079", "SEP-133"],
        "bar_increment": 0,
    }
