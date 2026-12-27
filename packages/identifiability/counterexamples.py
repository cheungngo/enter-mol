"""Counterexample Witnesses distinguishing local refutation from global characterization."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.identifiability.fibres import FibreWitness


@dataclass(frozen=True)
class CounterexampleWitness:
    witness_id: str
    refuted_assertion: str
    record_pair: tuple[str, str]
    observation_signature: str
    observed_discrepancy: float
    minimax_error_bound: float
    host_id: str
    establishes: tuple[str, ...]
    does_not_establish: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "witness_id": self.witness_id,
            "refuted_assertion": self.refuted_assertion,
            "record_pair": list(self.record_pair),
            "observation_signature": self.observation_signature,
            "observed_discrepancy": round(self.observed_discrepancy, 6),
            "minimax_error_bound": round(self.minimax_error_bound, 6),
            "host_id": self.host_id,
            "establishes": list(self.establishes),
            "does_not_establish": list(self.does_not_establish),
        }


def witness_from_fibre_collision(
    witness_id: str,
    fw: FibreWitness,
    representation_name: str,
) -> CounterexampleWitness:
    return CounterexampleWitness(
        witness_id=witness_id,
        refuted_assertion=f"Target property factors uniquely through {representation_name} on {fw.host_id}.",
        record_pair=(fw.lower_id, fw.upper_id),
        observation_signature=fw.observation,
        observed_discrepancy=fw.diameter,
        minimax_error_bound=fw.minimax_lower_bound,
        host_id=fw.host_id,
        establishes=(
            f"No deterministic model restricted strictly to {representation_name} can achieve worst-case error < {fw.minimax_lower_bound:.4f} {fw.unit} on ({fw.lower_id}, {fw.upper_id}).",
        ),
        does_not_establish=(
            "Does not prove that richer 3D/chiral/ensemble representations remain ambiguous.",
            "Does not establish failure across unobserved chemical series.",
        ),
    )
