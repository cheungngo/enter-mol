"""Central `ScientificRegistry` loading and cross-validating all YAML records in `registry/`."""
from __future__ import annotations

import os
from pathlib import Path
import yaml

from entermol.core.entities.models import (
    ConnectionEdge,
    DatasetRecord,
    EquationRecord,
    HypothesisRecord,
    ModelCard,
    OpenProblemRecord,
    PublicationRecord,
    ScientificClaim,
)
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.evidence.claims.separation import SeparationRuleEngine
from entermol.registry.datasets.loader import load_datasets
from entermol.registry.models.loader import load_models


def _default_registry_dir() -> Path:
    env_dir = os.environ.get("ENTERMOL_REGISTRY_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    # packages/registry/publications/loader.py -> repo root is 3 levels up
    return Path(__file__).resolve().parents[3] / "registry"


class ScientificRegistry:
    """Evidence registry at the center of EnterMol's architecture."""

    def __init__(
        self,
        models: dict[str, ModelCard],
        papers: dict[str, PublicationRecord],
        datasets: dict[str, DatasetRecord],
        claims: dict[str, ScientificClaim],
        equations: dict[str, EquationRecord],
        hypotheses: dict[str, HypothesisRecord],
        problems: dict[str, OpenProblemRecord],
        connections: list[ConnectionEdge],
    ) -> None:
        self.models = models
        self.papers = papers
        self.datasets = datasets
        self.claims = claims
        self.equations = equations
        self.hypotheses = hypotheses
        self.problems = problems
        self.connections = connections

    @classmethod
    def load(cls, registry_dir: Path | None = None) -> ScientificRegistry:
        root = (registry_dir or _default_registry_dir()).resolve()
        models = load_models(root / "models")
        datasets = load_datasets(root / "datasets")

        def _load_collection(subdir: str, model_cls: type):  # type: ignore[type-arg]
            coll: dict[str, object] = {}
            folder = root / subdir
            if not folder.exists():
                return coll
            for f in sorted(folder.glob("*.yaml")):
                if f.name == "connections.yaml":
                    continue
                raw = yaml.safe_load(f.read_text(encoding="utf-8"))
                if raw is None:
                    continue
                items = raw if isinstance(raw, list) else [raw]
                for item in items:
                    obj = model_cls.model_validate(item)
                    obj_id = obj.id  # type: ignore[attr-defined]
                    if obj_id in coll:
                        raise EpistemicInvariantError(f"Duplicate registry ID {obj_id!r} in {f}")
                    coll[obj_id] = obj
            return coll

        papers: dict[str, PublicationRecord] = _load_collection("papers", PublicationRecord)  # type: ignore[assignment]
        claims: dict[str, ScientificClaim] = _load_collection("claims", ScientificClaim)  # type: ignore[assignment]
        equations: dict[str, EquationRecord] = _load_collection("equations", EquationRecord)  # type: ignore[assignment]
        hypotheses: dict[str, HypothesisRecord] = _load_collection("hypotheses", HypothesisRecord)  # type: ignore[assignment]
        problems: dict[str, OpenProblemRecord] = _load_collection("problems", OpenProblemRecord)  # type: ignore[assignment]

        connections: list[ConnectionEdge] = []
        conn_file = root / "claims" / "connections.yaml"
        if conn_file.exists():
            raw_c = yaml.safe_load(conn_file.read_text(encoding="utf-8")) or []
            for item in raw_c:
                connections.append(ConnectionEdge.model_validate(item))

        reg = cls(
            models=models,
            papers=papers,
            datasets=datasets,
            claims=claims,
            equations=equations,
            hypotheses=hypotheses,
            problems=problems,
            connections=connections,
        )
        reg.verify_integrity()
        return reg

    def verify_integrity(self) -> dict[str, object]:
        """Cross-check foreign keys, global ID uniqueness, separation rules, and standing ledger locks."""
        global_ids: set[str] = set()
        for bucket_name, bucket in (
            ("models", self.models),
            ("papers", self.papers),
            ("datasets", self.datasets),
            ("claims", self.claims),
            ("equations", self.equations),
            ("hypotheses", self.hypotheses),
            ("problems", self.problems),
        ):
            for oid in bucket:
                if oid in global_ids:
                    raise EpistemicInvariantError(f"Cross-collection ID collision on {oid!r} ({bucket_name})")
                global_ids.add(oid)

        sep_engine = SeparationRuleEngine()
        for cid, claim in self.claims.items():
            if claim.paper_id not in self.papers:
                raise EpistemicInvariantError(f"Claim {cid} references unregistered paper {claim.paper_id!r}")
            if claim.dataset_id and claim.dataset_id not in self.datasets:
                raise EpistemicInvariantError(f"Claim {cid} references unregistered dataset {claim.dataset_id!r}")
            if claim.model_id and claim.model_id not in self.models:
                raise EpistemicInvariantError(f"Claim {cid} references unregistered model {claim.model_id!r}")
            violations = sep_engine.audit_claim(claim)
            if violations:
                raise EpistemicInvariantError(f"Separation rule violation in {cid}: {violations[0].detail}")

        for hid, hyp in self.hypotheses.items():
            if hyp.premise_eligible is not False or hyp.bar_increment != 0:
                raise EpistemicInvariantError(f"Hypothesis {hid} broke non-promotional lock.")
            for cid in hyp.supporting_evidence + hyp.contradicting_evidence:
                if cid not in self.claims:
                    raise EpistemicInvariantError(f"Hypothesis {hid} references unknown claim {cid!r}")

        return {
            "verified": True,
            "counts": {
                "models": len(self.models),
                "papers": len(self.papers),
                "datasets": len(self.datasets),
                "claims": len(self.claims),
                "equations": len(self.equations),
                "hypotheses": len(self.hypotheses),
                "problems": len(self.problems),
                "connections": len(self.connections),
            },
            "bar_increment_lock": 0,
        }
