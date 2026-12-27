"""FutureHouse ether0 (24B Apache-2.0 RLVR chemical reasoning model) supplied-output & benchmark adapter."""
from __future__ import annotations

from entermol.chemistry.reasoning.evaluator import (
    ReasoningBenchmarkItem,
    decompose_reasoning_response,
    evaluate_verifiable_reasoning_benchmark,
)


class Ether0Adapter:
    def metadata(self) -> dict[str, object]:
        return {
            "model_id": "MODEL-ETHER0-24B",
            "name": "ether0 (24B RLVR Chemistry Reasoner)",
            "base_model": "Mistral-Small-24B-Instruct-2501",
            "license": "Apache-2.0",
            "model_type": "GENERATIVE_REASONER",
            "separates_chain_of_thought_from_verified_answer": True,
        }

    def capabilities(self) -> list[str]:
        return ["published_rlvr_benchmark_import", "supplied_smiles_answer_verification", "reasoning_trace_quarantine"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return "items" in artifact or "final_answer" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[object]:
        if "items" in results:
            items = [ReasoningBenchmarkItem(**it) for it in results["items"]]  # type: ignore[union-attr,arg-type]
            return [evaluate_verifiable_reasoning_benchmark(items, model_id="MODEL-ETHER0-24B").to_dict()]
        decomp = decompose_reasoning_response(
            item_id=f"{entity_id}-{run_id}",
            raw_trace=str(results.get("reasoning_trace", "")),
            final_answer=str(results["final_answer"]) if results.get("final_answer") is not None else None,
            registered_fact_ids=set(results.get("registered_fact_ids", [])),  # type: ignore[arg-type]
            cited_fact_ids=list(results.get("cited_fact_ids", [])),  # type: ignore[arg-type]
        )
        return [decomp]
