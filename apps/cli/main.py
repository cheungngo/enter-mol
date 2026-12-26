"""EnterMol command-line interface (`entermol`)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from entermol.agents.evidence.companion import EnterMolCompanion
from entermol.agents.reporting.observatory import generate_observatory_report
from entermol.benchmarks.metrics.fibre import ObservationalFibreAuditor
from entermol.chemistry.descriptors.calculator import analyze_molecule
from entermol.chemistry.fingerprints.morgan import circular_fingerprint
from entermol.core.entities.models import ReasoningMode
from entermol.core.validation.ast_guard import scan_python_tree_for_traps
from entermol.evidence.verification.problem_ledger import ProblemBarLedger, evaluate_pilot_formula
from entermol.literature.retrieval.hard_filter import EvidenceScopeFilter
from entermol.registry.publications.loader import ScientificRegistry
from entermol.structure.alignment.kabsch import compare_coordinates
from entermol.structure.parsers.pdb import parse_pdb
from entermol.structure.validation.posebusters_like import validate_pose_geometry
import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="entermol", description="λ EnterMol — Open Molecular Intelligence CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-ledger", help="Verify registry integrity, SEP-001..010, and AST epistemic guards")

    p_ask = sub.add_parser("ask", help="Ask an evidence-grounded molecular research question")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--mode", choices=["grounded", "develop", "plain"], default="grounded")
    p_ask.add_argument("--papers", nargs="*", default=None, help="Hard-filter paper IDs (e.g. PAPER-0002)")
    p_ask.add_argument("--no-preprints", action="store_true", help="Hard-exclude preprints")

    p_mol = sub.add_parser("molecule", help="Analyze SMILES chemical identity, descriptors, and Murcko scaffold")
    p_mol.add_argument("smiles", type=str)
    p_mol.add_argument("--name", type=str, default="Compound")

    p_str = sub.add_parser("structure-compare", help="Compare predicted vs reference PDB with Kabsch RMSD & PoseBusters check")
    p_str.add_argument("predicted_pdb", type=Path)
    p_str.add_argument("reference_pdb", type=Path)

    sub.add_parser("problems", help="Display standing open problems with filled/muted/empty bar segments")

    p_pil = sub.add_parser("conjecture-pilot", help="Recalculate a conjecture's non-promotional pilot formula")
    p_pil.add_argument("hypothesis_id", type=str)

    sub.add_parser("fibre-demo", help="Run observational fibre identifiability check on R/S enantiomer cliff")

    p_rep = sub.add_parser("report", help="Generate the Molecular Intelligence Research Observatory Markdown report")
    p_rep.add_argument("--period", type=str, default="2025–2026")
    p_rep.add_argument("--output", type=Path, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reg = ScientificRegistry.load()

    if args.cmd == "verify-ledger":
        integrity = reg.verify_integrity()
        repo_root = Path(__file__).resolve().parents[2]
        traps = scan_python_tree_for_traps([repo_root / "packages", repo_root / "adapters", repo_root / "apps"])
        if traps:
            print(json.dumps({"verified": False, "ast_traps": [asdict(t) for t in traps]}, indent=2))
            return 1
        print(json.dumps({"registry": integrity, "ast_epistemic_traps": 0}, indent=2))
        return 0

    if args.cmd == "ask":
        companion = EnterMolCompanion(reg)
        scope = EvidenceScopeFilter(
            selected_paper_ids=frozenset(args.papers) if args.papers else None,
            include_preprints=not args.no_preprints,
        )
        ans = companion.ask(args.question, mode=ReasoningMode(args.mode), scope=scope)
        print(ans.answer_markdown)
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
        md = generate_observatory_report(reg, period=args.period)
        if args.output:
            args.output.write_text(md, encoding="utf-8")
        else:
            print(md)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
