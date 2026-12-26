"""Isolated model adapters implementing the canonical EnterMol `ModelAdapter` protocol."""

from entermol.adapters.aimnet.adapter import AIMNet2Adapter
from entermol.adapters.boltz.adapter import Boltz2Adapter
from entermol.adapters.chai.adapter import Chai1Adapter
from entermol.adapters.mace.adapter import MaceOffAdapter
from entermol.adapters.openfold.adapter import OpenFold3Adapter
from entermol.adapters.openmm.adapter import OpenMMAdapter
from entermol.adapters.protenix.adapter import ProtenixAdapter
from entermol.adapters.txgemma.adapter import TxGemmaAdapter
from typing import Protocol


class ModelAdapter(Protocol):
    def metadata(self) -> dict[str, object]: ...
    def capabilities(self) -> list[str]: ...
    def validate_artifact(self, artifact: dict[str, object]) -> bool: ...
    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[object]: ...


ADAPTER_CATALOG: dict[str, object] = {
    "MODEL-BOLTZ-2": Boltz2Adapter(),
    "MODEL-OPENFOLD3": OpenFold3Adapter(),
    "MODEL-CHAI-1": Chai1Adapter(),
    "MODEL-PROTENIX-V1": ProtenixAdapter(version="v1"),
    "MODEL-PROTENIX-V2": ProtenixAdapter(version="v2"),
    "MODEL-MACE-OFF24": MaceOffAdapter(),
    "MODEL-AIMNET2-MACRO": AIMNet2Adapter(),
    "ENGINE-OPENMM": OpenMMAdapter(),
    "MODEL-TXGEMMA-27B": TxGemmaAdapter(),
}

__all__ = [
    "ADAPTER_CATALOG",
    "AIMNet2Adapter",
    "Boltz2Adapter",
    "Chai1Adapter",
    "MaceOffAdapter",
    "ModelAdapter",
    "OpenFold3Adapter",
    "OpenMMAdapter",
    "ProtenixAdapter",
    "TxGemmaAdapter",
]
