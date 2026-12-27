"""Central `ScientificRegistry` v0.2 loading and cross-validating all YAML records in `registry/`."""
from __future__ import annotations

import os
from pathlib import Path
import yaml

from entermol.core.entities.models import (
    ConditionalBridgeContract,
    ConnectionEdge,
    DatasetRecord,
    EquationRecord,
    HypothesisRecord,
    LicensePolicyRecord,
    MetricProfileRecord,
    ModelCard,
    OpenProblemRecord,
    PublicationRecord,
    ScientificClaim,
)
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.core.scientific_host import ScientificHost
from entermol.credibility.context_of_use import ContextOfUseRecord, RegulatoryPolicyRecord
from entermol.ensembles.records import EnsembleRecord
from entermol.evidence.claims.separation import SEPARATION_RULES, SeparationRuleEngine
from entermol.registry.datasets.loader import load_datasets
from entermol.registry.models.loader import load_models


def _default_registry_dir() -> Path:
    env_dir = os.environ.get("ENTERMOL_REGISTRY_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return Path(__file__).resolve().parents[3] / "registry"


class ScientificRegistry:
    """Versioned Scientific Evidence Registry at the center of EnterMol v0.2.0 (`ENTER-MOL-Λ2`)."""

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
        hosts: dict[str, ScientificHost] | None = None,
        bridges: dict[str, ConditionalBridgeContract] | None = None,
        metrics: dict[str, MetricProfileRecord] | None = None,
        licenses: dict[str, LicensePolicyRecord] | None = None,
        ensembles: dict[str, EnsembleRecord] | None = None,
        contexts_of_use: dict[str, ContextOfUseRecord] | None = None,
        regulatory_policies: dict[str, RegulatoryPolicyRecord] | None = None,
        benchmark_runs: dict[str, dict[str, object]] | None = None,
    ) -> None:
        self.models = models
        self.papers = papers
        self.datasets = datasets
        self.claims = claims
        self.equations = equations
        self.hypotheses = hypotheses
        self.problems = problems
        self.connections = connections
        self.hosts = hosts or {}
        self.bridges = bridges or {}
        self.metrics = metrics or {}
        self.licenses = licenses or {}
        self.ensembles = ensembles or {}
        self.contexts_of_use = contexts_of_use or {}
        self.regulatory_policies = regulatory_policies or {}
        self.benchmark_runs = benchmark_runs or {}

    @classmethod
    def load(cls, registry_dir: Path | None = None) -> ScientificRegistry:
        root = (registry_dir or _default_registry_dir()).resolve()
        models = load_models(root / "models")
        datasets = load_datasets(root / "datasets")

        def _load_collection(subdir: str, model_cls: type, id_attr: str = "id", exclude_names: set[str] | None = None):  # type: ignore[type-arg]
            coll: dict[str, object] = {}
            folder = root / subdir
            if not folder.exists():
                return coll
            skip = exclude_names or set()
            for f in sorted(folder.glob("*.yaml")):
                if f.name in skip:
                    continue
                raw = yaml.safe_load(f.read_text(encoding="utf-8"))
                if raw is None:
                    continue
                items = raw if isinstance(raw, list) else [raw]
                for item in items:
                    obj = model_cls.model_validate(item)
                    obj_id = getattr(obj, id_attr)
                    if obj_id in coll:
                        raise EpistemicInvariantError(f"Duplicate registry ID {obj_id!r} in {f}")
                    coll[obj_id] = obj
            return coll

        papers: dict[str, PublicationRecord] = _load_collection("papers", PublicationRecord)  # type: ignore[assignment]
        claims: dict[str, ScientificClaim] = _load_collection(
            "claims", ScientificClaim, exclude_names={"connections.yaml"}
        )  # type: ignore[assignment]
        equations: dict[str, EquationRecord] = _load_collection("equations", EquationRecord)  # type: ignore[assignment]
        hypotheses: dict[str, HypothesisRecord] = _load_collection("hypotheses", HypothesisRecord)  # type: ignore[assignment]
        problems: dict[str, OpenProblemRecord] = _load_collection("problems", OpenProblemRecord)  # type: ignore[assignment]
        hosts: dict[str, ScientificHost] = _load_collection("hosts", ScientificHost)  # type: ignore[assignment]
        bridges: dict[str, ConditionalBridgeContract] = _load_collection("bridges", ConditionalBridgeContract)  # type: ignore[assignment]
        metrics: dict[str, MetricProfileRecord] = _load_collection("metrics", MetricProfileRecord)  # type: ignore[assignment]
        licenses: dict[str, LicensePolicyRecord] = _load_collection("licenses", LicensePolicyRecord)  # type: ignore[assignment]

        connections: list[ConnectionEdge] = []
        conn_file = root / "claims" / "connections.yaml"
        if conn_file.exists():
            raw_c = yaml.safe_load(conn_file.read_text(encoding="utf-8")) or []
            for item in raw_c:
                connections.append(ConnectionEdge.model_validate(item))

        ensembles: dict[str, EnsembleRecord] = {}
        ens_file = root / "benchmark_runs" / "ensembles_catalog.yaml"
        if ens_file.exists():
            for item in yaml.safe_load(ens_file.read_text(encoding="utf-8")) or []:
                rec = EnsembleRecord.model_validate(item)
                ensembles[rec.ensemble_id] = rec

        benchmark_runs: dict[str, dict[str, object]] = {}
        runs_file = root / "benchmark_runs" / "runs_catalog.yaml"
        if runs_file.exists():
            for item in yaml.safe_load(runs_file.read_text(encoding="utf-8")) or []:
                rid = str(item["id"])
                benchmark_runs[rid] = dict(item)

        contexts_of_use: dict[str, ContextOfUseRecord] = {}
        cou_file = root / "credibility" / "contexts_of_use.yaml"
        if cou_file.exists():
            for item in yaml.safe_load(cou_file.read_text(encoding="utf-8")) or []:
                cou = ContextOfUseRecord.model_validate(item)
                contexts_of_use[cou.id] = cou

        regulatory_policies: dict[str, RegulatoryPolicyRecord] = {}
        pol_file = root / "credibility" / "regulatory_policies.yaml"
        if pol_file.exists():
            for item in yaml.safe_load(pol_file.read_text(encoding="utf-8")) or []:
                pol = RegulatoryPolicyRecord.model_validate(item)
                regulatory_policies[pol.policy_id] = pol

        reg = cls(
            models=models,
            papers=papers,
            datasets=datasets,
            claims=claims,
            equations=equations,
            hypotheses=hypotheses,
            problems=problems,
            connections=connections,
            hosts=hosts,
            bridges=bridges,
            metrics=metrics,
            licenses=licenses,
            ensembles=ensembles,
            contexts_of_use=contexts_of_use,
            regulatory_policies=regulatory_policies,
            benchmark_runs=benchmark_runs,
        )
        reg.verify_integrity()
        return reg

    def resolve_model(self, id_or_slug: str) -> ModelCard:
        if id_or_slug in self.models:
            return self.models[id_or_slug]
        norm = id_or_slug.lower().replace("_", "-").replace(".", "")
        for mid, card in self.models.items():
            cand_id = mid.lower().replace("_", "-").replace(".", "")
            cand_name = card.name.lower().replace("_", "-").replace(".", "")
            cand_ver = f"{card.name}-{card.version}".lower().replace("_", "-").replace(".", "")
            if norm in (cand_id, cand_name, cand_ver) or norm in cand_name or norm in cand_id:
                return card
        raise EpistemicInvariantError(f"Unregistered model identifier or slug: {id_or_slug!r}")

    def verify_integrity(self, strict: bool = False) -> dict[str, object]:
        """Cross-check foreign keys, global ID uniqueness, 40 separation rules, and standing ledger locks."""
        global_ids: set[str] = set()
        for bucket_name, bucket in (
            ("models", self.models),
            ("papers", self.papers),
            ("datasets", self.datasets),
            ("claims", self.claims),
            ("equations", self.equations),
            ("hypotheses", self.hypotheses),
            ("problems", self.problems),
            ("hosts", self.hosts),
            ("bridges", self.bridges),
            ("metrics", self.metrics),
            ("licenses", self.licenses),
            ("ensembles", self.ensembles),
            ("contexts_of_use", self.contexts_of_use),
            ("regulatory_policies", self.regulatory_policies),
            ("benchmark_runs", self.benchmark_runs),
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
            if claim.host_id and self.hosts and claim.host_id not in self.hosts:
                raise EpistemicInvariantError(f"Claim {cid} references unregistered host {claim.host_id!r}")
            violations = sep_engine.audit_claim(claim)
            if violations:
                raise EpistemicInvariantError(f"Separation rule violation in {cid}: {violations[0].detail}")

        for hid, hyp in self.hypotheses.items():
            if hyp.premise_eligible is not False or hyp.bar_increment != 0:
                raise EpistemicInvariantError(f"Hypothesis {hid} broke non-promotional lock.")
            for cid in hyp.supporting_evidence + hyp.contradicting_evidence:
                if cid not in self.claims:
                    raise EpistemicInvariantError(f"Hypothesis {hid} references unknown claim {cid!r}")

        for bid, br in self.bridges.items():
            if br.bar_increment != 0:
                raise EpistemicInvariantError(f"Bridge {bid} broke BAR_INCREMENT = 0 lock.")
            if self.hosts and br.host_id not in self.hosts:
                raise EpistemicInvariantError(f"Bridge {bid} references unknown host {br.host_id!r}")

        for cou_id, cou in self.contexts_of_use.items():
            if cou.model.id not in self.models:
                raise EpistemicInvariantError(f"ContextOfUse {cou_id} references unknown model {cou.model.id!r}")

        if strict:
            for e in self.connections:
                if e.source_id not in global_ids:
                    raise EpistemicInvariantError(f"Edge {e.edge_id} references unknown source {e.source_id!r}")
                if e.target_id not in global_ids:
                    raise EpistemicInvariantError(f"Edge {e.edge_id} references unknown target {e.target_id!r}")

        return {
            "verified": True,
            "release_codename": "ENTER-MOL-Λ2",
            "separation_rules_enforced": len(SEPARATION_RULES),
            "counts": {
                "models": len(self.models),
                "papers": len(self.papers),
                "datasets": len(self.datasets),
                "claims": len(self.claims),
                "equations": len(self.equations),
                "hypotheses": len(self.hypotheses),
                "problems": len(self.problems),
                "connections": len(self.connections),
                "hosts": len(self.hosts),
                "bridges": len(self.bridges),
                "metrics": len(self.metrics),
                "licenses": len(self.licenses),
                "ensembles": len(self.ensembles),
                "contexts_of_use": len(self.contexts_of_use),
                "regulatory_policies": len(self.regulatory_policies),
                "benchmark_runs": len(self.benchmark_runs),
            },
            "bar_increment_lock": 0,
        }
