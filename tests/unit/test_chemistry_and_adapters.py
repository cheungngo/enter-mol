from __future__ import annotations

from entermol.adapters import ADAPTER_CATALOG, Boltz2Adapter, MaceOffAdapter, ProtenixAdapter, TxGemmaAdapter
from entermol.chemistry import (
    analyze_molecule,
    circular_fingerprint,
    render_molecule_svg,
    tanimoto_similarity,
)
from entermol.evidence import SeparationRuleEngine


def test_smiles_descriptors_murcko_and_svg() -> None:
    # Paracetamol: CC(=O)Nc1ccc(O)cc1 -> C8H9NO2
    res = analyze_molecule("CC(=O)Nc1ccc(O)cc1", name="Paracetamol")
    rec = res.value
    assert rec.molecular_formula == "C8H9NO2"
    assert 150.0 < rec.molecular_weight < 152.5
    assert rec.ring_count == 1
    assert rec.hbd == 2  # amide NH + phenolic OH
    assert rec.hba == 2
    assert rec.scaffold_signature.startswith("SCAFF-")

    # Ibuprofen and Paracetamol both have a single benzene ring core -> identical generic Murcko ring signature
    ibu = analyze_molecule("CC(C)Cc1ccc(C(C)C(=O)O)cc1", name="Ibuprofen").value
    assert ibu.scaffold_signature == rec.scaffold_signature

    fp1 = circular_fingerprint("CC(=O)Nc1ccc(O)cc1")
    fp2 = circular_fingerprint("CC(=O)Oc1ccccc1C(=O)O")  # Aspirin
    sim = tanimoto_similarity(fp1, fp2)
    assert 0.05 < sim < 0.85

    svg = render_molecule_svg("CC(=O)Nc1ccc(O)cc1")
    assert svg.startswith("<svg") and "</svg>" in svg


def test_adapters_preserve_boltz_dual_heads_and_license_splits() -> None:
    boltz = Boltz2Adapter()
    raw = {"affinity_pred_value": -2.3, "affinity_probability_binary": 0.91, "iptm": 0.87}
    assert boltz.validate_artifact(raw) is True
    preds = boltz.normalize_results(raw, entity_id="MOL-TYK2-1", run_id="RUN-1")
    endpoints = {p.endpoint for p in preds}
    assert endpoints == {
        "binding_affinity_log10_ic50_um",
        "binding_probability_binary",
        "structural_confidence_iptm",
    }
    assert SeparationRuleEngine().audit_boltz_dual_outputs(preds) == []

    # Protenix v1 vs v2 license distinction (SEP-009)
    assert ProtenixAdapter("v1").metadata()["weights_commercially_open"] is True
    assert ProtenixAdapter("v2").metadata()["weights_commercially_open"] is False

    # MACE-OFF flags charged molecules as OUT_OF_DOMAIN
    mace = MaceOffAdapter()
    charged_preds = mace.normalize_results(
        {"energies": [-10.0, -9.8], "unit": "eV", "elements": ["C", "H", "N"], "formal_charge": 1},
        entity_id="MOL-CATION",
        run_id="RUN-2",
    )
    assert charged_preds[0].applicability_domain.value == "OUT_OF_DOMAIN"

    # TxGemma separates quantitative score from conversational chat explanation (SEP-007)
    tx_out = TxGemmaAdapter().normalize_results(
        {"endpoint": "BBB_Martins", "predict_score": 0.82, "chat_explanation": "Lipophilic aromatic core aids passive diffusion."},
        entity_id="MOL-1",
        run_id="RUN-3",
    )
    separated = tx_out[1]
    assert separated["quantitative_prediction"]["evidence_class"] == "PREDICTED"
    assert separated["conversational_rationale"]["evidence_class"] == "INFERRED"
    assert separated["conversational_rationale"]["established_biological_mechanism"] is False
    assert len(ADAPTER_CATALOG) == 15
