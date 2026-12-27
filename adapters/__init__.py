"""Isolated model & benchmark adapters implementing the canonical EnterMol `ModelAdapter` protocol."""

from typing import Protocol

from entermol.adapters.aimnet.adapter import AIMNet2Adapter
from entermol.adapters.bioemu.adapter import BioEmuV1Adapter
from entermol.adapters.bioemu2.adapter import BioEmu2Adapter
from entermol.adapters.boltz.adapter import Boltz2Adapter
from entermol.adapters.cell_eval.adapter import CellEval2025Adapter
from entermol.adapters.cell_eval2.adapter import CellEval2026Adapter
from entermol.adapters.chai.adapter import Chai1Adapter
from entermol.adapters.ether0.adapter import Ether0Adapter
from entermol.adapters.mace.adapter import MaceOffAdapter
from entermol.adapters.openfold.adapter import OpenFold3Adapter
from entermol.adapters.openmm.adapter import OpenMMAdapter
from entermol.adapters.protenix.adapter import ProtenixAdapter
from entermol.adapters.txgemma.adapter import TxGemmaAdapter
from entermol.adapters.uma.adapter import UmaReferenceAdapter


class ModelAdapter(Protocol):
    def metadata(self) -> dict[str, object]: ...
    def capabilities(self) -> list[str]: ...
    def validate_artifact(self, artifact: dict[str, object]) -> bool: ...
    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[object]: ...


LEGACY_V01_ADAPTER_KEYS: frozenset[str] = frozenset(
    {
        "MODEL-BOLTZ-2",
        "MODEL-OPENFOLD3",
        "MODEL-CHAI-1",
        "MODEL-PROTENIX-V1",
        "MODEL-PROTENIX-V2",
        "MODEL-MACE-OFF24",
        "MODEL-AIMNET2-MACRO",
        "ENGINE-OPENMM",
        "MODEL-TXGEMMA-27B",
    }
)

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
    "MODEL-BIOEMU-V1": BioEmuV1Adapter(),
    "MODEL-BIOEMU-2": BioEmu2Adapter(),
    "MODEL-UMA-S-1P2P1": UmaReferenceAdapter(),
    "MODEL-ETHER0-24B": Ether0Adapter(),
    "ADAPTER-CELL-EVAL-2025": CellEval2025Adapter(),
    "ADAPTER-CELL-EVAL2-2026": CellEval2026Adapter(),
}


ADAPTER_EXECUTION_LEVELS: dict[str, str] = {
    "MODEL-BOLTZ-2": "H1",
    "MODEL-OPENFOLD3": "H1",
    "MODEL-CHAI-1": "H1",
    "MODEL-PROTENIX-V1": "H1",
    "MODEL-PROTENIX-V2": "H0",
    "MODEL-MACE-OFF24": "H2",
    "MODEL-AIMNET2-MACRO": "H2",
    "ENGINE-OPENMM": "H2",
    "MODEL-TXGEMMA-27B": "H1",
    "MODEL-BIOEMU-V1": "H1",
    "MODEL-BIOEMU-2": "H1",
    "MODEL-UMA-S-1P2P1": "H2",
    "MODEL-ETHER0-24B": "H2",
    "ADAPTER-CELL-EVAL-2025": "H2",
    "ADAPTER-CELL-EVAL2-2026": "H2",
}

__all__ = [
    "ADAPTER_EXECUTION_LEVELS",
    "ADAPTER_CATALOG",
    "AIMNet2Adapter",
    "BioEmu2Adapter",
    "BioEmuV1Adapter",
    "Boltz2Adapter",
    "CellEval2025Adapter",
    "CellEval2026Adapter",
    "Chai1Adapter",
    "Ether0Adapter",
    "LEGACY_V01_ADAPTER_KEYS",
    "MaceOffAdapter",
    "ModelAdapter",
    "OpenFold3Adapter",
    "OpenMMAdapter",
    "ProtenixAdapter",
    "TxGemmaAdapter",
    "UmaReferenceAdapter",
]
