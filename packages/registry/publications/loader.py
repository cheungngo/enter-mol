"""Central `ScientificRegistry` v1.0.0 (`ENTER-MOL-Λ7` · `EC-2026 · EMOL04–EMOL09 · Λ7`) loading and cross-validating all YAML records in `registry/`."""
from __future__ import annotations

import os
from pathlib import Path
import yaml

from entermol.calculus.contracts import verify_algorithm_contracts
from entermol.calculus.formula_registry import verify_all_executable_formulas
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
from entermol.namespaces import LOGICAL_MODULE_REGISTRY
from entermol.registry.datasets.loader import load_datasets
from entermol.registry.models.loader import load_models


def _default_registry_dir() -> Path:
    env_dir = os.environ.get("ENTERMOL_REGISTRY_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return Path(__file__).resolve().parents[3] / "registry"


class ScientificRegistry:
    """Versioned Scientific Evidence Registry at the center of EnterMol v1.0.0 (`ENTER-MOL-Λ7`)."""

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
        algorithms: dict[str, dict[str, object]] | None = None,
        representations: dict[str, dict[str, object]] | None = None,
        measurement_contracts: dict[str, dict[str, object]] | None = None,
        uncertainty_contracts: dict[str, dict[str, object]] | None = None,
        evaluation_views: dict[str, dict[str, object]] | None = None,
        separation_rules_catalog: dict[str, dict[str, object]] | None = None,
        emol04_studies: dict[str, dict[str, object]] | None = None,
        observation_contracts: dict[str, dict[str, object]] | None = None,
        counterexamples: dict[str, dict[str, object]] | None = None,
        invariance_contracts: dict[str, dict[str, object]] | None = None,
        emc_manuscripts: dict[str, dict[str, object]] | None = None,
        emol_suites: dict[str, dict[str, object]] | None = None,
        algorithm_contracts: dict[str, dict[str, object]] | None = None,
        resolution_ladder_v1: dict[str, dict[str, object]] | None = None,
        resolution_ladder_v2: dict[str, dict[str, object]] | None = None,
        representation_compatibility: dict[str, dict[str, object]] | None = None,
        grok_crosswalk: dict[str, dict[str, object]] | None = None,
        grok_crosswalk_locks: dict[str, object] | None = None,
        lambda7_contracts: dict[str, dict[str, object]] | None = None,
        mathematical_assumptions: dict[str, dict[str, object]] | None = None,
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
        self.algorithms = algorithms or {}
        self.representations = representations or {}
        self.measurement_contracts = measurement_contracts or {}
        self.uncertainty_contracts = uncertainty_contracts or {}
        self.evaluation_views = evaluation_views or {}
        self.separation_rules_catalog = separation_rules_catalog or {}
        self.emol04_studies = emol04_studies or {}
        self.observation_contracts = observation_contracts or {}
        self.counterexamples = counterexamples or {}
        self.invariance_contracts = invariance_contracts or {}
        self.emc_manuscripts = emc_manuscripts or {}
        self.emol_suites = emol_suites or {}
        self.algorithm_contracts = algorithm_contracts or {}
        self.resolution_ladder_v1 = resolution_ladder_v1 or {}
        self.resolution_ladder_v2 = resolution_ladder_v2 or {}
        self.representation_compatibility = representation_compatibility or {}
        self.grok_crosswalk = grok_crosswalk or {}
        self.grok_crosswalk_locks = grok_crosswalk_locks or {}
        self.lambda7_contracts = lambda7_contracts or {}
        self.mathematical_assumptions = mathematical_assumptions or {}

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

        def _load_dict_collection(rel_file: str, key_name: str = "id") -> dict[str, dict[str, object]]:
            out: dict[str, dict[str, object]] = {}
            fpath = root / rel_file
            if not fpath.exists():
                return out
            raw = yaml.safe_load(fpath.read_text(encoding="utf-8")) or []
            items = raw if isinstance(raw, list) else [raw]
            for item in items:
                oid = str(item[key_name])
                if oid in out:
                    raise EpistemicInvariantError(f"Duplicate registry ID {oid!r} in {fpath}")
                out[oid] = dict(item)
            return out

        papers: dict[str, PublicationRecord] = _load_collection("papers", PublicationRecord)  # type: ignore[assignment]
        claims: dict[str, ScientificClaim] = _load_collection(
            "claims", ScientificClaim, exclude_names={"connections.yaml"}
        )  # type: ignore[assignment]
        equations: dict[str, EquationRecord] = _load_collection("equations", EquationRecord)  # type: ignore[assignment]
        hypotheses: dict[str, HypothesisRecord] = _load_collection("hypotheses", HypothesisRecord)  # type: ignore[assignment]
        problems: dict[str, OpenProblemRecord] = _load_collection("problems", OpenProblemRecord)  # type: ignore[assignment]
        hosts: dict[str, ScientificHost] = _load_collection("hosts", ScientificHost)  # type: ignore[assignment]
        bridges: dict[str, ConditionalBridgeContract] = _load_collection(
            "bridges", ConditionalBridgeContract, exclude_names={"grok_manuscript_crosswalk.yaml"}
        )  # type: ignore[assignment]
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

        benchmark_runs = _load_dict_collection("benchmark_runs/runs_catalog.yaml")
        emol04_studies = _load_dict_collection("benchmark_runs/emol04_programme.yaml")
        emol_suites = _load_dict_collection("benchmark_runs/emol_suites_roadmap.yaml")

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

        algorithms = _load_dict_collection("algorithms/algorithms_catalog.yaml")
        representations = _load_dict_collection("representations/representations_catalog.yaml")
        measurement_contracts = _load_dict_collection("measurement_contracts/measurement_contracts.yaml")
        uncertainty_contracts = _load_dict_collection("uncertainty_contracts/uncertainty_contracts.yaml")
        evaluation_views = _load_dict_collection("evaluation_views/evaluation_views.yaml")
        separation_rules_catalog = _load_dict_collection("separation_rules/separation_rules_v04.yaml")
        observation_contracts = _load_dict_collection("observation_contracts/observation_contracts.yaml")
        counterexamples = _load_dict_collection("counterexamples/counterexamples_catalog.yaml")
        invariance_contracts = _load_dict_collection("invariance.yaml")
        emc_manuscripts = _load_dict_collection("manuscripts/emc_manuscripts_series.yaml")
        algorithm_contracts = _load_dict_collection("algorithm_contracts/algorithm_contracts_v2.yaml")
        resolution_ladder_v1 = _load_dict_collection("representations/resolution_ladder_v1.yaml")
        resolution_ladder_v2 = _load_dict_collection("representations/resolution_ladder_v2.yaml")
        representation_compatibility = _load_dict_collection("representations/compatibility.yaml")

        grok_crosswalk: dict[str, dict[str, object]] = {}
        grok_crosswalk_locks: dict[str, object] = {}
        cw_file = root / "bridges" / "grok_manuscript_crosswalk.yaml"
        if cw_file.exists():
            cw_raw = yaml.safe_load(cw_file.read_text(encoding="utf-8")) or {}
            grok_crosswalk_locks = dict(cw_raw.get("standing_ledger_locks", {}))
            for entry in cw_raw.get("entries", []):
                bid = str(entry["bridge_id"])
                if bid in grok_crosswalk:
                    raise EpistemicInvariantError(f"Duplicate grok_crosswalk bridge_id {bid!r}.")
                grok_crosswalk[bid] = dict(entry)

        lambda7_contracts = _load_dict_collection("contracts/lambda7_algorithm_contracts.yaml")

        mathematical_assumptions: dict[str, dict[str, object]] = {}
        ma_dir = root / "mathematical_assumptions"
        if ma_dir.exists():
            for f in sorted(ma_dir.glob("*.yaml")):
                items = yaml.safe_load(f.read_text(encoding="utf-8")) or []
                for item in items:
                    aid = str(item["id"])
                    if aid in mathematical_assumptions:
                        raise EpistemicInvariantError(f"Duplicate mathematical assumption ID {aid!r}.")
                    mathematical_assumptions[aid] = dict(item)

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
            algorithms=algorithms,
            representations=representations,
            measurement_contracts=measurement_contracts,
            uncertainty_contracts=uncertainty_contracts,
            evaluation_views=evaluation_views,
            separation_rules_catalog=separation_rules_catalog,
            emol04_studies=emol04_studies,
            observation_contracts=observation_contracts,
            counterexamples=counterexamples,
            invariance_contracts=invariance_contracts,
            emc_manuscripts=emc_manuscripts,
            emol_suites=emol_suites,
            algorithm_contracts=algorithm_contracts,
            resolution_ladder_v1=resolution_ladder_v1,
            resolution_ladder_v2=resolution_ladder_v2,
            representation_compatibility=representation_compatibility,
            grok_crosswalk=grok_crosswalk,
            grok_crosswalk_locks=grok_crosswalk_locks,
            lambda7_contracts=lambda7_contracts,
            mathematical_assumptions=mathematical_assumptions,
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
        """Cross-check foreign keys, global ID uniqueness, 136 separation rules, crosswalk governance locks, and executable EMC formulas."""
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
            ("algorithms", self.algorithms),
            ("representations", self.representations),
            ("measurement_contracts", self.measurement_contracts),
            ("uncertainty_contracts", self.uncertainty_contracts),
            ("evaluation_views", self.evaluation_views),
            ("separation_rules_catalog", self.separation_rules_catalog),
            ("emol04_studies", self.emol04_studies),
            ("observation_contracts", self.observation_contracts),
            ("counterexamples", self.counterexamples),
            ("invariance_contracts", self.invariance_contracts),
            ("emc_manuscripts", self.emc_manuscripts),
            ("emol_suites", self.emol_suites),
            ("algorithm_contracts", self.algorithm_contracts),
            ("resolution_ladder_v1", self.resolution_ladder_v1),
            ("resolution_ladder_v2", self.resolution_ladder_v2),
            ("representation_compatibility", self.representation_compatibility),
            ("grok_crosswalk", self.grok_crosswalk),
            ("lambda7_contracts", self.lambda7_contracts),
            ("mathematical_assumptions", self.mathematical_assumptions),
        ):
            for k in bucket:
                if k in global_ids:
                    raise EpistemicInvariantError(f"Global registry ID collision on {k!r} in {bucket_name}")
                global_ids.add(k)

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

        for sid, study in self.emol04_studies.items():
            if study.get("bar_increment") != 0:
                raise EpistemicInvariantError(f"EMOL04 study {sid} violated BAR_INCREMENT = 0.")

        for ms_id, ms in self.emc_manuscripts.items():
            if ms.get("bar_increment") != 0:
                raise EpistemicInvariantError(f"EMC manuscript {ms_id} violated BAR_INCREMENT = 0.")

        for suite_id, suite in self.emol_suites.items():
            if suite.get("bar_increment") != 0:
                raise EpistemicInvariantError(f"EMOL suite {suite_id} violated BAR_INCREMENT = 0.")

        for aid, alg in self.algorithms.items():
            if alg.get("bar_increment") != 0:
                raise EpistemicInvariantError(f"Algorithm {aid} violated BAR_INCREMENT = 0.")

        if self.grok_crosswalk_locks:
            if (
                self.grok_crosswalk_locks.get("bar_increment") != 0
                or self.grok_crosswalk_locks.get("is_premise") is not False
                or self.grok_crosswalk_locks.get("host_c_created") is not False
                or self.grok_crosswalk_locks.get("transfer_status") != "ANALOGY_DECLARED"
            ):
                raise EpistemicInvariantError("grok_manuscript_crosswalk standing_ledger_locks violated.")

        for cw_id, cw in self.grok_crosswalk.items():
            if cw.get("bar_increment") != 0 or cw.get("is_premise") is not False or cw.get("transfer_status") != "ANALOGY_DECLARED":
                raise EpistemicInvariantError(f"Grok crosswalk {cw_id} violated standing analogy/non-premise locks.")

        for l7_id, l7 in self.lambda7_contracts.items():
            transfer = dict(l7.get("transfer", {})) if isinstance(l7.get("transfer"), dict) else {}
            if transfer.get("bar_increment") != 0 or transfer.get("status") != "ANALOGY_DECLARED":
                raise EpistemicInvariantError(f"Lambda7 contract {l7_id} violated transfer locks.")

        exec_formulas_check = verify_all_executable_formulas(self.equations)
        alg_contracts_check = verify_algorithm_contracts()

        if strict:
            for e in self.connections:
                if e.source_id not in global_ids:
                    raise EpistemicInvariantError(f"Edge {e.edge_id} references unknown source {e.source_id!r}")
                if e.target_id not in global_ids:
                    raise EpistemicInvariantError(f"Edge {e.edge_id} references unknown target {e.target_id!r}")

        return {
            "verified": True,
            "version": "1.0.0",
            "release_codename": "ENTER-MOL-Λ7",
            "programme_id": "EC-2026 · EMOL04–EMOL09 · Λ7",
            "separation_rules_enforced": len(SEPARATION_RULES),
            "logical_modules_registered": len(LOGICAL_MODULE_REGISTRY),
            "executable_formulas_verified": exec_formulas_check["executable_count"],
            "algorithm_contracts_verified": alg_contracts_check["contracts_verified"],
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
                "algorithms": len(self.algorithms),
                "representations": len(self.representations),
                "measurement_contracts": len(self.measurement_contracts),
                "uncertainty_contracts": len(self.uncertainty_contracts),
                "evaluation_views": len(self.evaluation_views),
                "separation_rules_catalog": len(self.separation_rules_catalog),
                "emol04_studies": len(self.emol04_studies),
                "observation_contracts": len(self.observation_contracts),
                "counterexamples": len(self.counterexamples),
                "invariance_contracts": len(self.invariance_contracts),
                "emc_manuscripts": len(self.emc_manuscripts),
                "emol_suites": len(self.emol_suites),
                "algorithm_contracts": len(self.algorithm_contracts),
                "resolution_ladder_v1": len(self.resolution_ladder_v1),
                "resolution_ladder_v2": len(self.resolution_ladder_v2),
                "representation_compatibility": len(self.representation_compatibility),
                "grok_crosswalk": len(self.grok_crosswalk),
                "lambda7_contracts": len(self.lambda7_contracts),
                "mathematical_assumptions": len(self.mathematical_assumptions),
            },
            "automatic_contradiction_resolution": False,
            "bar_increment_lock": 0,
        }
