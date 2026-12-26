"""Scientific computation routes: Chemistry, Structure comparison, Conformer physics, ADMET, and Fibre audits."""
from __future__ import annotations

from dataclasses import asdict
from fastapi import APIRouter, HTTPException
import numpy as np
from pydantic import BaseModel, Field

from entermol.api.services.state import get_run_store
from entermol.benchmarks.metrics.fibre import ObservationalFibreAuditor
from entermol.benchmarks.splits.leakage import audit_dataset_leakage
from entermol.chemistry.descriptors.calculator import analyze_molecule
from entermol.chemistry.fingerprints.morgan import circular_fingerprint
from entermol.chemistry.visualization.svg2d import render_molecule_svg
from entermol.core.provenance.envelope import compute_sha256
from entermol.physics.conformers.boltzmann import analyze_conformer_ensemble
from entermol.structure.alignment.kabsch import compare_coordinates
from entermol.structure.parsers.pdb import parse_pdb
from entermol.structure.validation.posebusters_like import validate_pose_geometry
from entermol.therapeutics.evaluation.metrics import evaluate_binary_classification

router = APIRouter(prefix="/api/v1", tags=["science"])


class MoleculeAnalyzeRequest(BaseModel):
    smiles: str
    name: str = "QueryCompound"


class StructureCompareRequest(BaseModel):
    predicted_pdb: str
    reference_pdb: str


class ConformerRequest(BaseModel):
    energies_kcal_mol: list[float]
    temperature_k: float = 298.15
    bioactive_index: int | None = None


class LeakageAuditRequest(BaseModel):
    train_smiles: list[str]
    test_smiles: list[str]
    tanimoto_threshold: float = 0.85
    model_training_cutoff: str | None = None
    test_release_dates: list[str] | None = None


class FibreAuditRequest(BaseModel):
    smiles_list: list[str]
    target_values: list[float]
    include_chirality: bool = False
    tolerance: float = Field(default=0.30, ge=0.0)


class BinaryEvalRequest(BaseModel):
    y_true: list[int]
    y_prob: list[float]


@router.post("/chemistry/analyze")
def chemistry_analyze(req: MoleculeAnalyzeRequest) -> dict[str, object]:
    try:
        res = analyze_molecule(req.smiles, name=req.name)
        svg = render_molecule_svg(req.smiles)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    manifest = get_run_store().create_run_manifest(
        workflow="molecular_analysis",
        inputs=[{"smiles": req.smiles, "digest": compute_sha256(req.smiles)}],
    )
    return {"result": res.to_dict(), "svg_2d": svg, "run_manifest": manifest.model_dump()}


@router.post("/structure/compare")
def structure_compare(req: StructureCompareRequest) -> dict[str, object]:
    try:
        pred = parse_pdb(req.predicted_pdb, name="predicted")
        ref = parse_pdb(req.reference_pdb, name="reference")
        metrics = compare_coordinates(pred.coords, ref.coords)
        validity = validate_pose_geometry(pred)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    manifest = get_run_store().create_run_manifest(
        workflow="structure_comparison",
        inputs=[
            {"role": "predicted_pdb", "digest": compute_sha256(req.predicted_pdb)},
            {"role": "reference_pdb", "digest": compute_sha256(req.reference_pdb)},
        ],
    )
    return {
        "alignment": {
            "n_atoms": metrics.n_atoms,
            "rmsd_angstrom": metrics.rmsd_angstrom,
            "tm_score": metrics.tm_score,
            "lddt": metrics.lddt,
        },
        "physical_validity": asdict(validity),
        "run_manifest": manifest.model_dump(),
    }


@router.post("/physics/conformers")
def physics_conformers(req: ConformerRequest) -> dict[str, object]:
    res = analyze_conformer_ensemble(
        req.energies_kcal_mol,
        temperature_k=req.temperature_k,
        bioactive_index=req.bioactive_index,
    )
    return res.to_dict()


@router.post("/benchmarks/audit-leakage")
def benchmarks_leakage(req: LeakageAuditRequest) -> dict[str, object]:
    rep = audit_dataset_leakage(
        train_smiles=req.train_smiles,
        test_smiles=req.test_smiles,
        tanimoto_threshold=req.tanimoto_threshold,
        model_training_cutoff=req.model_training_cutoff,
        test_release_dates=req.test_release_dates,
    )
    return asdict(rep)


@router.post("/benchmarks/fibre-identifiability")
def benchmarks_fibre(req: FibreAuditRequest) -> dict[str, object]:
    fps = np.vstack([circular_fingerprint(s, include_chirality=req.include_chirality) for s in req.smiles_list])
    ids = [f"MOL-{i + 1}" for i in range(len(req.smiles_list))]
    rep = ObservationalFibreAuditor().audit(ids, fps, req.target_values, tolerance=req.tolerance)
    return asdict(rep)


@router.post("/therapeutics/evaluate")
def therapeutics_evaluate(req: BinaryEvalRequest) -> dict[str, object]:
    return evaluate_binary_classification(req.y_true, req.y_prob).to_dict()
