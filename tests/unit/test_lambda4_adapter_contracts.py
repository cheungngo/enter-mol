from __future__ import annotations

import pytest

from adapters import ADAPTER_CATALOG, ADAPTER_EXECUTION_LEVELS
from entermol.core.execution_level import ExecutionLevel, verify_honest_execution_claim
from entermol.core.schemas.lifted import EpistemicInvariantError


@pytest.mark.parametrize("adapter_key", sorted(ADAPTER_CATALOG.keys()))
def test_adapter_metadata_and_capabilities_contract(adapter_key: str) -> None:
    adapter = ADAPTER_CATALOG[adapter_key]
    meta = adapter.metadata()  # type: ignore[attr-defined]
    caps = adapter.capabilities()  # type: ignore[attr-defined]
    assert isinstance(meta, dict)
    assert len(meta) >= 2
    assert isinstance(caps, list)
    assert len(caps) >= 1


@pytest.mark.parametrize("adapter_key", sorted(ADAPTER_CATALOG.keys()))
def test_adapter_discloses_hardware_honest_execution_level_h0_to_h2(adapter_key: str) -> None:
    assert adapter_key in ADAPTER_EXECUTION_LEVELS
    lvl_str = ADAPTER_EXECUTION_LEVELS[adapter_key]
    assert lvl_str in {"H0", "H1", "H2"}


@pytest.mark.parametrize("adapter_key", sorted(ADAPTER_CATALOG.keys()))
def test_cpu_profile_adapter_cannot_falsely_claim_h4_or_h5_validation(adapter_key: str) -> None:
    lvl_str = ADAPTER_EXECUTION_LEVELS[adapter_key]
    parsed = lvl_str in {"H1", "H2"}
    recomp = lvl_str == "H2"
    with pytest.raises(EpistemicInvariantError):
        verify_honest_execution_claim(
            ExecutionLevel.H4_INDEPENDENT_BENCHMARK_VALIDATED,
            artifact_parsed=parsed,
            outputs_recomputed=recomp,
            model_executed=False,
            independent_benchmark=False,
        )
    with pytest.raises(EpistemicInvariantError):
        verify_honest_execution_claim(
            ExecutionLevel.H5_INDEPENDENT_EXPERIMENTALLY_VALIDATED,
            artifact_parsed=parsed,
            outputs_recomputed=recomp,
            model_executed=False,
            independent_wetlab=False,
        )
