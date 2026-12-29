"""EnterMol v1.0.0 (`ENTER-MOL-Λ7` · `EC-2026 · EMOL04–EMOL09`) command-line research interface (`entermol`)."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import yaml

import numpy as np

from entermol.agents.evidence.companion import EnterMolCompanion
from entermol.agents.reporting.observatory import generate_observatory_report
from entermol.atomistic.domain_audit import compare_atomistic_reports
from entermol.atomistic.reference_sets import AtomisticEvaluationReport
from entermol.benchmarks.metrics.fibre import ObservationalFibreAuditor
from entermol.benchmarks.splits.cohorts import (
    BenchmarkRecordMeta,
    audit_training_manifest_leakage,
    build_common_temporal_cohort,
    materialize_benchmark_views,
)
from entermol.calibration.group_conformal import audit_group_conformal_coverage, evaluate_coverage_deficit_summary
from entermol.chemistry.descriptors.calculator import analyze_molecule
from entermol.chemistry.fingerprints.morgan import circular_fingerprint
from entermol.core.entities.models import ReasoningMode
from entermol.core.validation.ast_guard import scan_python_tree_for_traps
from entermol.credibility.dossier import build_credibility_dossier
from entermol.credibility.frontier_stability import estimate_frontier_stability
from entermol.credibility.license_audit import audit_all_model_licenses, audit_model_license
from entermol.credibility.reproducibility import summarize_reproducibility_posture
from entermol.credibility.robust_pareto import ParetoCandidate, evaluate_interval_pareto_frontier
from entermol.ensembles.reports import audit_ensemble_artifact
from entermol.evidence.bridge_contracts import evaluate_bridge
from entermol.evidence.claims.separation import SEPARATION_RULES, SeparationRuleEngine
from entermol.evidence.contradictions.detector import ContradictionDetector
from entermol.evidence.emol03_reconciliation import summarize_emol03_r2_reconciliation
from entermol.evidence.information_value import CandidateEvidenceSource, rank_evidence_acquisition_candidates
from entermol.evidence.lineage.graph import PremiseClosureEngine
from entermol.evidence.verification.problem_ledger import ProblemBarLedger, evaluate_pilot_formula
from entermol.identifiability.fibres import FibreRecord, audit_exact_fibres_detailed
from entermol.identifiability.loss_bounds import audit_fibres
from entermol.literature.retrieval.hard_filter import EvidenceScopeFilter
from entermol.perturbation.evaluation_reports import build_cellular_benchmark_report
from entermol.registry.publications.loader import ScientificRegistry
from entermol.structure.alignment.kabsch import compare_coordinates
from entermol.structure.parsers.pdb import parse_pdb
from entermol.structure.validation.posebusters_like import validate_pose_geometry
from entermol.transport.transport_penalty import audit_genomic_and_faers_boundary, compute_transport_penalty

ALL_12_MODES = [m.value for m in ReasoningMode]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="entermol",
        description="λ EnterMol v1.0.0 (ENTER-MOL-Λ7 · EC-2026 · EMOL04–EMOL09) — TRACE & Enter Molecular Calculus CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify-ledger", help="Verify registry integrity, SEP-001..136, executable EMC formulas, and AST epistemic guards")
    p_ver.add_argument("--strict", action="store_true", help="Verify strict edge endpoint closure across all 23 collections")

    p_reg = sub.add_parser("registry", help="Registry inspection and validation")
    reg_sub = p_reg.add_subparsers(dest="registry_cmd", required=True)
    reg_sub.add_parser("validate", help="Validate all registry collections and schemas")

    p_ev = sub.add_parser("evidence", help="Audit registered scientific claims, premises, and separation rules")
    ev_sub = p_ev.add_subparsers(dest="evidence_cmd", required=True)
    p_ev_aud = ev_sub.add_parser("audit", help="Run full Molecular Evidence Calculus audit")
    p_ev_aud.add_argument("--all", action="store_true", dest="audit_all")

    p_mod = sub.add_parser("model", help="Inspect model provenance, training cutoff, lineage, and 8-axis licensing")
    mod_sub = p_mod.add_subparsers(dest="model_cmd", required=True)
    p_mod_ins = mod_sub.add_parser("inspect", help="Inspect a registered model by ID or slug (e.g. uma-s-1.2.1)")
    p_mod_ins.add_argument("model_query", type=str)

    p_ens = sub.add_parser("ensemble", help="Audit conformational ensemble artifacts (BioEmu / BioEmu-2)")
    ens_sub = p_ens.add_subparsers(dest="ensemble_cmd", required=True)
    p_ens_aud = ens_sub.add_parser("audit", help="Audit ensemble sample semantics and survival statistics")
    p_ens_aud.add_argument("artifact_path", type=Path)

    p_atom = sub.add_parser("atomistic", help="Universal atomistic reference comparability and domain MAE")
    atom_sub = p_atom.add_subparsers(dest="atomistic_cmd", required=True)
    p_atom_cmp = atom_sub.add_parser("compare", help="Compare two registered atomistic evaluation JSON reports")
    p_atom_cmp.add_argument("left_report", type=Path)
    p_atom_cmp.add_argument("right_report", type=Path)

    p_bench = sub.add_parser("benchmark", help="Leakage-aware benchmark manifest and common temporal cohort audit")
    bench_sub = p_bench.add_subparsers(dest="benchmark_cmd", required=True)
    p_bench_aud = bench_sub.add_parser("audit", help="Audit training cutoffs and VIEW-001..VIEW-015 cohorts")
    p_bench_aud.add_argument("--manifest", type=Path, required=True)
    bench_sub.add_parser("validate-manifests", help="Validate all manifests in benchmarks/manifests/")

    p_fib = sub.add_parser("fibre", help="Observational Fibre Auditor & minimax ambiguity bounds")
    fib_sub = p_fib.add_subparsers(dest="fibre_cmd", required=True)
    p_fib_aud = fib_sub.add_parser("audit", help="Audit observational fibre collisions from a CSV fixture")
    p_fib_aud.add_argument("--input", type=Path, required=True)

    p_br = sub.add_parser("bridge", help="Inspect Conditional Scientific Bridge Contracts")
    br_sub = p_br.add_subparsers(dest="bridge_cmd", required=True)
    p_br_exp = br_sub.add_parser("explain", help="Explain bridge status, premises, and falsifiers")
    p_br_exp.add_argument("bridge_id", type=str)

    p_cell = sub.add_parser("cell", help="Cellular perturbation benchmark provenance (Tahoe-100M / cell-eval / cell-eval2)")
    cell_sub = p_cell.add_subparsers(dest="cell_cmd", required=True)
    p_cell_rep = cell_sub.add_parser("report", help="Inspect a registered cellular perturbation benchmark")
    p_cell_rep.add_argument("--benchmark", type=str, required=True)

    p_cred = sub.add_parser("credibility", help="Context-of-Use credibility and reproducibility dossiers")
    cred_sub = p_cred.add_subparsers(dest="credibility_cmd", required=True)
    p_cred_dos = cred_sub.add_parser("dossier", help="Generate a non-compensatory COU credibility dossier")
    p_cred_dos.add_argument("--context", type=str, required=True)

    p_lic = sub.add_parser("license", help="Eight-axis checkpoint licensing audit")
    lic_sub = p_lic.add_subparsers(dest="license_cmd", required=True)
    p_lic_aud = lic_sub.add_parser("audit", help="Audit checkpoint licenses")
    p_lic_aud.add_argument("--all", action="store_true", dest="audit_all")

    p_prob_v2 = sub.add_parser("problem", help="Examine a standing scientific open problem")
    prob_sub = p_prob_v2.add_subparsers(dest="problem_cmd", required=True)
    p_prob_show = prob_sub.add_parser("show", help="Show a standing open problem card and segmented bars")
    p_prob_show.add_argument("problem_id", type=str)

    # Companion 4.0 (12 modes)
    p_ask = sub.add_parser("ask", help="Ask an evidence-grounded molecular research question across 12 Companion 4.0 modes")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--mode", choices=ALL_12_MODES, default="grounded")
    p_ask.add_argument("--papers", nargs="*", default=None, help="Hard-filter paper IDs")
    p_ask.add_argument("--no-preprints", action="store_true", help="Hard-exclude preprints")

    # Λ4 Scientific Subcommands
    sub.add_parser("reconcile-emol03", help="Run full 18-item EMOL03_R2 baseline reconciliation audit")

    p_cc = sub.add_parser("claim-challenge", help="Inspect the 8-facet Claim Challenge bundle for a registered claim")
    p_cc.add_argument("claim_id", type=str)

    p_sie2 = sub.add_parser("sie2-audit", help="Run linear-time O(n) SIE 2.0 loss-matched empirical fibre bounds")
    p_sie2.add_argument("--input", type=Path, default=None, help="Optional CSV with observation,target columns")

    sub.add_parser("calibrate-audit", help="Audit group-conditional conformal coverage deficit (EMOL03vQ benchmark)")
    sub.add_parser("pareto-audit", help="Run Hard-Gated Interval Pareto 3.0 with zero-variance axis quarantine")
    sub.add_parser("transport-audit", help="Evaluate molecular-to-genomic transport penalty and FAERS role_cod boundaries")
    sub.add_parser("voi-rank", help="Rank missing independent evidence sources by lineage-discounted VOI_c(e)")

    # Preserved v0.1 / v0.2 commands
    p_mol = sub.add_parser("molecule", help="Analyze SMILES chemical identity, descriptors, and Murcko scaffold")
    p_mol.add_argument("smiles", type=str)
    p_mol.add_argument("--name", type=str, default="Compound")

    p_str = sub.add_parser("structure-compare", help="Compare predicted vs reference PDB with Kabsch RMSD & PoseBusters check")
    p_str.add_argument("predicted_pdb", type=Path)
    p_str.add_argument("reference_pdb", type=Path)

    sub.add_parser("problems", help="Display all standing open problems with filled/muted/empty bar segments")

    p_pil = sub.add_parser("conjecture-pilot", help="Recalculate a conjecture's non-promotional pilot formula")
    p_pil.add_argument("hypothesis_id", type=str)

    sub.add_parser("fibre-demo", help="Run observational fibre identifiability check on R/S enantiomer cliff")

    p_rep = sub.add_parser("report", help="Generate the Molecular Intelligence Research Observatory report")
    p_rep.add_argument("--period", type=str, default="2025–2026")
    p_rep.add_argument("--include-unknowns", action="store_true", default=True)
    p_rep.add_argument("--include-contradictions", action="store_true", default=True)
    p_rep.add_argument("--include-license-audit", action="store_true", default=True)
    p_rep.add_argument("--format", choices=["markdown", "html"], default="markdown", dest="report_format")
    p_rep.add_argument("--output", type=Path, default=None)


    # --- ENTER-MOL-Λ5 (v0.8.0) Flagship TRACE & Enter Molecular Calculus commands ---
    p_trace = sub.add_parser("trace", help="Run flagship TRACE 10-step scientific inference & emit enter-mol-trace/1.0 certificate")
    p_trace.add_argument("--endpoint", default="pKi_human_target", help="Registered endpoint identifier")
    p_trace.add_argument("--host", default="HOST-BIOCHEM-HUMAN-PKI", help="Registered scientific host identifier")
    p_trace.add_argument("--representation", default="REP-R2", help="Representation rung ID")
    p_trace.add_argument("--loss", default="squared_error", choices=["squared_error", "rmse", "absolute_error", "minimax_error", "classification_error"])
    p_trace.add_argument("--claim-id", default="CLAIM-TRACE-EMOL08")
    p_trace.add_argument("--nominal-coverage", type=float, default=0.90)
    p_trace.add_argument("--observed-coverage", type=float, default=None, help="Optional user-reported observed coverage (defaults to None / UNEVALUATED)")
    p_trace.add_argument("--demo", action="store_true", help="Explicitly run synthetic demonstration fixture (SYNTHETIC_FIXTURE / DEMONSTRATION_ONLY)")
    p_trace.add_argument("--observations", type=Path, default=None, help="Optional JSON list of observation dicts")
    p_trace.add_argument("--output", type=Path, default=None, help="Optional path to export trace_certificate.json")

    p_inv = sub.add_parser("invariance", help="EMIT molecular scalar invariance & SO(3) force equivariance testing (Section 18 E)")
    inv_sub = p_inv.add_subparsers(dest="inv_cmd", required=True)
    p_inv_aud = inv_sub.add_parser("audit", help="Audit invariance/equivariance artifact against registry/invariance.yaml")
    p_inv_aud.add_argument("--artifact", type=Path, default=None, help="Optional JSON artifact with energies/forces")
    p_inv_aud.add_argument("--contract", type=Path, default=Path("registry/invariance.yaml"), help="Invariance contract YAML")

    sub.add_parser("noncommutativity", help="Run EMNA pipeline commutator audits (deduplicate-vs-split & censor-vs-log10)")

    sub.add_parser("grok-crosswalk", help="Inspect ENTER-MOL-GROK-CROSSWALK/1.0 Companion bridges and governance locks")
    sub.add_parser("noisy-recovery", help="Run ALG-NRR-1 exact deterministic minimax noisy scalar recovery audit")
    sub.add_parser("nuisance-observability", help="Run ALG-NPTO-1 nuisance-projected target observability audit")
    p_rc = sub.add_parser("replay-certificate", help="Run ALG-TRACE-SYNTH-1 8-check air-gapped TRACE certificate replay")
    p_rc.add_argument("--certificate", type=Path, default=None, help="Optional path to trace_certificate.json")
    p_ce = sub.add_parser("counterexamples", help="Run EMCE counterexample search against universal molecular claims")
    p_ce.add_argument("--statement", default=None, help="Optional universal claim text to challenge")

    sub.add_parser("assay-connectivity", help="Compute bipartite Assay Connectivity & Identifiability Certificate")
    sub.add_parser("hodge-cycle", help="Run TCR thermodynamic cycle closure & weighted graph Hodge decomposition")

    p_form = sub.add_parser("formula-inspect", help="Verify and inspect executable EMC-* equations in the formula registry")
    p_form.add_argument("--equation-id", default=None, help="Optional specific equation_id (e.g. EMC-SIE-002)")

    sub.add_parser("manuscripts", help="List all 18 registered EMC01-A..EMC06-C mathematical manuscript specifications")
    sub.add_parser("namespaces", help="List all 36 M01..M36 logical scientific modules")
    sub.add_parser("contracts", help="Inspect Λ6 typed AlgorithmContracts, ScientificStatus enum, and enter.grok.me principles")

    return parser


def _audit_manifest_file(manifest_path: Path) -> dict[str, object]:
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if "records" not in raw or "models" not in raw:
        return {"manifest_path": str(manifest_path), "schema_type": "v01_endpoint_manifest", "valid": "benchmark_id" in raw}
    models_map: dict[str, str | None] = {
        mid: mspec.get("training_cutoff")
        for mid, mspec in raw["models"].items()
    }
    rec_objs = [BenchmarkRecordMeta(**r) for r in raw["records"]]
    cohort = build_common_temporal_cohort(rec_objs, models_map)
    views = materialize_benchmark_views(rec_objs, models_map)
    per_model_leakage = {
        mid: audit_training_manifest_leakage(
            training_manifest_supplied=bool(mspec.get("manifest_disclosed", False)),
            training_cutoff=mspec.get("training_cutoff"),
            record_release_dates=[r.public_release_date for r in rec_objs],
        ).to_dict()
        for mid, mspec in raw["models"].items()
    }
    return {
        "manifest_id": raw.get("manifest_id"),
        "common_cohort": cohort,
        "views": views,
        "per_model_leakage": per_model_leakage,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reg = ScientificRegistry.load()
    repo_root = Path(__file__).resolve().parents[2]

    if args.cmd == "verify-ledger":
        integrity = reg.verify_integrity(strict=bool(args.strict))
        traps = scan_python_tree_for_traps([repo_root / "packages", repo_root / "adapters", repo_root / "apps"])
        if traps:
            print(json.dumps({"verified": False, "ast_traps": [asdict(t) for t in traps]}, indent=2))
            return 1
        print(json.dumps({"registry": integrity, "ast_epistemic_traps": 0}, indent=2))
        return 0

    if args.cmd == "registry" and args.registry_cmd == "validate":
        print(json.dumps(reg.verify_integrity(strict=True), indent=2))
        return 0

    if args.cmd == "evidence" and args.evidence_cmd == "audit":
        sep = SeparationRuleEngine()
        claim_violations = {
            cid: [asdict(v) for v in sep.audit_claim(c)]
            for cid, c in reg.claims.items()
            if sep.audit_claim(c)
        }
        contradictions = [
            asdict(ct) for ct in ContradictionDetector(hosts=reg.hosts).detect(list(reg.claims.values()))
        ]
        bridges = {bid: evaluate_bridge(br).to_dict() for bid, br in reg.bridges.items()}
        print(
            json.dumps(
                {
                    "separation_rules_total": len(SEPARATION_RULES),
                    "claim_violations": claim_violations,
                    "contradictions": contradictions,
                    "bridges": bridges,
                    "bar_increment": 0,
                },
                indent=2,
            )
        )
        return 0 if not claim_violations else 1

    if args.cmd == "model" and args.model_cmd == "inspect":
        card = reg.resolve_model(args.model_query)
        lineage = PremiseClosureEngine(reg.connections, list(reg.hypotheses.values()))
        print(
            json.dumps(
                {
                    "model": card.model_dump(),
                    "license_audit": audit_model_license(card),
                    "reproducibility": summarize_reproducibility_posture(card, list(reg.claims.values())),
                    "shared_lineage_peers": lineage.shared_lineage_peers(card.id),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "ensemble" and args.ensemble_cmd == "audit":
        res = audit_ensemble_artifact(args.artifact_path)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.cmd == "atomistic" and args.atomistic_cmd == "compare":
        left = AtomisticEvaluationReport.model_validate(json.loads(args.left_report.read_text(encoding="utf-8")))
        right = AtomisticEvaluationReport.model_validate(json.loads(args.right_report.read_text(encoding="utf-8")))
        cmp_res = compare_atomistic_reports(left, right)
        print(json.dumps(cmp_res.to_dict(), indent=2))
        return 0

    if args.cmd == "benchmark":
        if args.benchmark_cmd == "audit":
            print(json.dumps(_audit_manifest_file(args.manifest), indent=2))
            return 0
        if args.benchmark_cmd == "validate-manifests":
            manifests_dir = repo_root / "benchmarks" / "manifests"
            results = [_audit_manifest_file(p) for p in sorted(manifests_dir.glob("*.yaml"))]
            print(json.dumps({"validated_manifests": len(results), "results": results}, indent=2))
            return 0

    if args.cmd == "fibre" and args.fibre_cmd == "audit":
        rows: list[FibreRecord] = []
        with args.input.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                t_raw = (row.get("target") or "").strip()
                u_raw = (row.get("uncertainty_half_width") or "").strip()
                rows.append(
                    FibreRecord(
                        id=row["id"].strip(),
                        observation=row["observation"].strip(),
                        target=float(t_raw) if t_raw else None,
                        unit=(row.get("unit") or "dimensionless").strip() or "dimensionless",
                        host_id=(row.get("host_id") or "HOST-DEFAULT").strip() or "HOST-DEFAULT",
                        uncertainty_half_width=float(u_raw) if u_raw else None,
                    )
                )
        summary = audit_exact_fibres_detailed(rows)
        print(json.dumps(summary.to_dict(), indent=2))
        return 0

    if args.cmd == "bridge" and args.bridge_cmd == "explain":
        br = reg.bridges[args.bridge_id]
        print(json.dumps({"contract": br.model_dump(), "evaluation": evaluate_bridge(br).to_dict()}, indent=2))
        return 0

    if args.cmd == "cell" and args.cell_cmd == "report":
        print(json.dumps(build_cellular_benchmark_report(args.benchmark), indent=2))
        return 0

    if args.cmd == "credibility" and args.credibility_cmd == "dossier":
        cou = reg.contexts_of_use[args.context]
        mod = reg.models[cou.model.id]
        dos = build_credibility_dossier(
            cou=cou,
            model=mod,
            claims=list(reg.claims.values()),
            policies=list(reg.regulatory_policies.values()),
        )
        print(json.dumps(dos.to_dict(), indent=2))
        return 0

    if args.cmd == "license" and args.license_cmd == "audit":
        print(json.dumps({"licenses": audit_all_model_licenses(reg.models)}, indent=2))
        return 0

    if args.cmd == "problem" and args.problem_cmd == "show":
        print(json.dumps(ProblemBarLedger(list(reg.problems.values())).get(args.problem_id), indent=2))
        return 0

    if args.cmd == "ask":
        companion = EnterMolCompanion(reg)
        scope = EvidenceScopeFilter(
            selected_paper_ids=frozenset(args.papers) if args.papers else None,
            include_preprints=not args.no_preprints,
            exclude_preprints=bool(args.no_preprints),
        )
        ans = companion.ask(args.question, mode=ReasoningMode(args.mode), scope=scope)
        print(ans.answer_markdown)
        return 0

    if args.cmd == "reconcile-emol03":
        print(json.dumps(summarize_emol03_r2_reconciliation(), indent=2))
        return 0

    if args.cmd == "claim-challenge":
        companion = EnterMolCompanion(reg)
        print(json.dumps(companion.challenge_claim(args.claim_id), indent=2))
        return 0

    if args.cmd == "sie2-audit":
        pairs: list[tuple[str, float]] = []
        if args.input is not None:
            with args.input.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    t_raw = (row.get("target") or "").strip()
                    if t_raw:
                        pairs.append((row["observation"].strip(), float(t_raw)))
        else:
            pairs = [
                ("ACHIRAL_FP_PHENYLETHANOL", 8.5),
                ("ACHIRAL_FP_PHENYLETHANOL", 5.0),
                ("ACHIRAL_FP_ETHYLBENZENE", 4.8),
            ]
        print(json.dumps(audit_fibres(pairs), indent=2))
        return 0

    if args.cmd == "calibrate-audit":
        cal_res = [0.05 + 0.01 * (i % 10) for i in range(40)]
        eval_res = [0.08] * 35 + [0.45] * 15
        eval_grp = ["seen_scaffold"] * 25 + ["novel_scaffold"] * 25
        rep = audit_group_conformal_coverage(cal_res, None, eval_res, eval_grp, alpha=0.10)
        rep["emol03vq_reference"] = {
            "auroc": 0.9019,
            "brier": 0.0376,
            "nominal_coverage": 0.9000,
            "empirical_coverage": 0.7354,
            "coverage_deficit": 0.1646,
        }
        print(json.dumps(rep, indent=2))
        return 0

    if args.cmd == "pareto-audit":
        cands = [
            ParetoCandidate("CAND-A", {"potency": (0.78, 0.86), "selectivity": (0.72, 0.82), "tractability": (1.0, 1.0)}),
            ParetoCandidate("CAND-B", {"potency": (0.60, 0.68), "selectivity": (0.55, 0.65), "tractability": (1.0, 1.0)}),
            ParetoCandidate("CAND-INELIGIBLE", {"potency": (0.95, 0.99), "selectivity": (0.95, 0.99), "tractability": (1.0, 1.0)}, license_eligible=False),
        ]
        front = evaluate_interval_pareto_frontier(cands)
        stab = estimate_frontier_stability(cands, n_resamples=64, seed=42)
        print(json.dumps({"frontier": front, "stability": stab}, indent=2))
        return 0

    if args.cmd == "transport-audit":
        pen = compute_transport_penalty([0.42, 0.46, 0.51, 0.49], [0.24, 0.27, 0.25, 0.26])
        faers_ss = audit_genomic_and_faers_boundary("adverse_event_reports", "primary_suspect_attribution", faers_role_cod="SS")
        bulk_sc = audit_genomic_and_faers_boundary("bulk_transcript_expression", "cell_specific_expression")
        print(json.dumps({"transport_penalty": pen, "faers_secondary_suspect_check": faers_ss, "bulk_to_cell_check": bulk_sc}, indent=2))
        return 0

    if args.cmd == "voi-rank":
        ranked = rank_evidence_acquisition_candidates(
            [
                CandidateEvidenceSource("EV-CAL-SHIFT", "Independent scaffold-shift calibration cohort", "EMOL03vQ deficit", 0.1646, 0.0250, 1.2, 0.05),
                CandidateEvidenceSource("EV-DUP-MIRROR", "Redundant mirror of training bioactivity table", "Volume only", 0.1262, 0.0900, 0.9, 0.95),
            ]
        )
        print(json.dumps({"ranked_candidates": ranked, "bar_increment": 0}, indent=2))
        return 0

    if args.cmd == "molecule":
        res = analyze_molecule(args.smiles, name=args.name)
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    if args.cmd == "structure-compare":
        pred = parse_pdb(args.predicted_pdb.read_text(encoding="utf-8"), name=args.predicted_pdb.name)
        ref = parse_pdb(args.reference_pdb.read_text(encoding="utf-8"), name=args.reference_pdb.name)
        metrics = compare_coordinates(pred.coords, ref.coords)
        val = validate_pose_geometry(pred)
        print(
            json.dumps(
                {
                    "rmsd_angstrom": metrics.rmsd_angstrom,
                    "tm_score": metrics.tm_score,
                    "lddt": metrics.lddt,
                    "pose_validity": asdict(val),
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "problems":
        print(json.dumps(ProblemBarLedger(list(reg.problems.values())).summary(), indent=2))
        return 0

    if args.cmd == "conjecture-pilot":
        hyp = reg.hypotheses[args.hypothesis_id]
        print(json.dumps(evaluate_pilot_formula(hyp), indent=2))
        return 0

    if args.cmd == "fibre-demo":
        smiles = ["C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1", "CCc1ccccc1"]
        p_ki = [8.4, 5.1, 4.9]
        fps_2d = np.vstack([circular_fingerprint(s, include_chirality=False) for s in smiles])
        rep = ObservationalFibreAuditor().audit(["(R)-enantiomer", "(S)-enantiomer", "achiral-analog"], fps_2d, p_ki)
        print(json.dumps(asdict(rep), indent=2))
        return 0

    if args.cmd == "report":
        content = generate_observatory_report(
            reg,
            period=args.period,
            include_unknowns=args.include_unknowns,
            include_contradictions=args.include_contradictions,
            include_license_audit=args.include_license_audit,
            output_format=args.report_format,
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content, encoding="utf-8")
        else:
            print(content)
        return 0

    if args.cmd == "trace":
        from entermol.calculus.trace import TRACE

        if args.observations is not None:
            # Strict file validation: raises FileNotFoundError if missing (ALG-001 / SEP-081)
            problem = TRACE.problem(
                endpoint=args.endpoint,
                host=args.host,
                observations=args.observations,
                representation=args.representation,
                loss=args.loss,
                claim_id=args.claim_id,
                nominal_coverage=args.nominal_coverage,
                observed_coverage=args.observed_coverage,
            )
        else:
            # Explicit demonstration mode permanently labelled SYNTHETIC_FIXTURE / DEMONSTRATION_ONLY
            problem = TRACE.demo(
                endpoint=args.endpoint,
                host=args.host,
                representation=args.representation,
                loss=args.loss,
                claim_id=args.claim_id,
            )
        report = (
            problem.audit_identity()
            .audit_measurement()
            .audit_comparability()
            .identify_fibres()
            .estimate_recovery_bounds()
            .audit_distribution_shift()
            .evaluate_calibration()
            .find_counterexamples()
            .check_premises()
            .certificate()
        )
        if args.output is not None:
            report.export(args.output)
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    if args.cmd == "invariance" and args.inv_cmd == "audit":
        from entermol.calculus.invariance import audit_scalar_invariance, audit_so3_force_equivariance
        from entermol.calculus.quotient_lattice import compute_policy_key

        contract_path = args.contract if args.contract.is_absolute() else (Path(__file__).resolve().parents[2] / args.contract)
        contracts = yaml.safe_load(contract_path.read_text(encoding="utf-8")) if contract_path.exists() else []
        theta = 0.7
        rot = np.array(
            [
                [float(np.cos(theta)), -float(np.sin(theta)), 0.0],
                [float(np.sin(theta)), float(np.cos(theta)), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        coords = [np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.2, 0.4]], dtype=float)]
        force_defect_scale = 1.0
        if args.artifact is not None and args.artifact.exists():
            art = json.loads(args.artifact.read_text(encoding="utf-8"))
            if "coordinates" in art:
                coords = [np.asarray(c, dtype=float) for c in art["coordinates"]]
            if "force_defect_scale" in art:
                force_defect_scale = float(art["force_defect_scale"])

        sc_rep = audit_scalar_invariance(
            "parent_desalting_invariance",
            ["CCO", "CCc1ccccc1", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"],
            transform_fn=lambda s: f"{s}.Cl",
            predictor_fn=lambda s: float(len(compute_policy_key(s, "parent"))),
            tolerance=1e-6,
        )
        so3_rep = audit_so3_force_equivariance(
            coords,
            rot,
            energy_fn=lambda x: 0.5 * float(np.sum((x - np.mean(x, axis=0)) ** 2)),
            force_fn=lambda x: -force_defect_scale * (x - np.mean(x, axis=0)),
            tolerance=1e-5,
        )
        overall = "PASSED" if (sc_rep["invariant_verified"] and so3_rep["energy_invariant"] and so3_rep["force_equivariant"]) else "VIOLATION_DETECTED"
        out = {
            "contracts_evaluated": len(contracts),
            "scalar_invariance": sc_rep,
            "so3_force_equivariance": so3_rep,
            "overall_status": overall,
            "math_principle": "Math01-A",
            "bar_increment": 0,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "noncommutativity":
        from entermol.calculus.noncommutativity import (
            audit_censor_clamp_vs_log_transform_noncommutativity,
            audit_deduplicate_vs_split_noncommutativity,
        )
        from entermol.calculus.quotient_lattice import MolecularIdentityRecord

        recs = [
            MolecularIdentityRecord("M1", "CCO", 5.1),
            MolecularIdentityRecord("M2", "CCC", 4.8),
            MolecularIdentityRecord("M3", "CCCC", 6.0),
            MolecularIdentityRecord("M4", "CCO.Cl", 5.2),
            MolecularIdentityRecord("M5", "CCCCC", 6.3),
        ]
        dedup_rep = audit_deduplicate_vs_split_noncommutativity(recs, identity_policy="parent", train_fraction=0.6)
        censor_rep = audit_censor_clamp_vs_log_transform_noncommutativity([50.0, 250.0, 10000.0, 25000.0], assay_ceiling_nm=10000.0)
        print(json.dumps({"deduplicate_vs_split": dedup_rep, "censor_vs_log10": censor_rep, "bar_increment": 0}, indent=2))
        return 0

    if args.cmd == "counterexamples":
        from entermol.calculus.closure import BUILT_IN_COUNTEREXAMPLES, challenge_universal_statement

        if args.statement:
            res = challenge_universal_statement(args.statement)
        else:
            res = {
                "registered_counterexamples": [
                    {
                        "witness_id": w.witness_id,
                        "target_claim_pattern": w.target_claim_pattern,
                        "domain_entity": w.domain_entity,
                        "refuted_universal_assertion": w.refuted_universal_assertion,
                        "applicable_rule": w.applicable_rule,
                        "source_study_id": w.source_study_id,
                    }
                    for w in BUILT_IN_COUNTEREXAMPLES
                ],
                "count": len(BUILT_IN_COUNTEREXAMPLES),
                "bar_increment": 0,
            }
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "assay-connectivity":
        from entermol.assays import compute_assay_connectivity_certificate

        obs = [
            ("CMPD-1", "ASSAY-A", 7.2),
            ("CMPD-2", "ASSAY-A", 6.5),
            ("CMPD-3", "ASSAY-B", 8.1),
            ("CMPD-4", "ASSAY-B", 7.9),
        ]
        cert = compute_assay_connectivity_certificate(obs)
        print(json.dumps(cert, indent=2))
        return 0

    if args.cmd == "hodge-cycle":
        from entermol.binding import FreeEnergyEdge, hodge_decompose_free_energy_network

        edges = [
            FreeEnergyEdge("E1", "LIG-A", "LIG-B", -1.20, 0.20),
            FreeEnergyEdge("E2", "LIG-B", "LIG-C", -0.80, 0.20),
            FreeEnergyEdge("E3", "LIG-C", "LIG-A", 2.45, 0.25),
        ]
        print(json.dumps(hodge_decompose_free_energy_network(edges), indent=2))
        return 0

    if args.cmd == "formula-inspect":
        from entermol.calculus.fibres import empirical_squared_bound
        from entermol.calculus.formula_registry import evaluate_executable_formula, verify_all_executable_formulas

        if args.equation_id:
            if args.equation_id == "EMC-SIE-002":
                out = evaluate_executable_formula(
                    reg.equations,
                    "EMC-SIE-002",
                    [("ACHIRAL_FP", 8.4), ("ACHIRAL_FP", 5.0), ("ETHYLBENZENE", 4.9)],
                )
            else:
                eq = reg.equations[args.equation_id]
                out = eq.model_dump()
            print(json.dumps(out, indent=2))
        else:
            summary = verify_all_executable_formulas(reg.equations)
            summary["demo_emc_sie_002"] = empirical_squared_bound([("ACHIRAL_FP", 8.4), ("ACHIRAL_FP", 5.0)])
            print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "manuscripts":
        print(json.dumps({"manuscripts": list(reg.emc_manuscripts.values()), "count": len(reg.emc_manuscripts), "bar_increment": 0}, indent=2))
        return 0

    if args.cmd == "namespaces":
        from entermol.namespaces import list_all_logical_modules

        mods = list_all_logical_modules()
        print(json.dumps({"modules": mods, "count": len(mods), "bar_increment": 0}, indent=2))
        return 0

    if args.cmd == "contracts":
        from entermol.calculus.contracts import (
            ALGORITHM_CONTRACTS,
            ENTER_GROK_EXECUTABLE_PRINCIPLES,
            ScientificStatus,
        )

        print(
            json.dumps(
                {
                    "contracts": {k: v.to_dict() for k, v in ALGORITHM_CONTRACTS.items()},
                    "scientific_statuses": [s.value for s in ScientificStatus],
                    "enter_grok_principles": list(ENTER_GROK_EXECUTABLE_PRINCIPLES),
                    "bar_increment": 0,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "grok-crosswalk":
        print(
            json.dumps(
                {
                    "schema": "ENTER-MOL-GROK-CROSSWALK/1.0",
                    "standing_ledger_locks": reg.grok_crosswalk_locks,
                    "count": len(reg.grok_crosswalk),
                    "entries": list(reg.grok_crosswalk.values()),
                    "bar_increment": 0,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "noisy-recovery":
        from entermol.identifiability.noisy_recovery import audit_noisy_scalar_recovery

        res_nrr = audit_noisy_scalar_recovery([[0.0], [0.1], [1.0]], [2.0, 5.0, 8.0], noise_radius=0.05)
        print(json.dumps(res_nrr, indent=2))
        return 0

    if args.cmd == "nuisance-observability":
        from entermol.identifiability.nuisance_projection import audit_nuisance_observability

        res_npto = audit_nuisance_observability(
            target_operator=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            nuisance_operator=[[0.0], [1.0], [1.0]],
            noise_radius=0.05,
        )
        print(json.dumps(res_npto, indent=2))
        return 0

    if args.cmd == "replay-certificate":
        from entermol.calculus.trace import TRACE
        from entermol.verification.certificate_replay import verify_trace_certificate_offline

        if args.certificate is not None:
            cert_obj = json.loads(args.certificate.read_text(encoding="utf-8"))
        else:
            cert_obj = TRACE.demo().certificate().to_dict()
        print(json.dumps(verify_trace_certificate_offline(cert_obj), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
