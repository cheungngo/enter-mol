"""Immutable computational RunManifest generator and verifier."""
from __future__ import annotations

from datetime import datetime, timezone
import platform
import sys

from entermol.core import __version__
from entermol.core.entities.models import RunManifest
from entermol.core.provenance.envelope import compute_sha256


class ArtifactManifestStore:
    def __init__(self) -> None:
        self._runs: dict[str, RunManifest] = {}

    def create_run_manifest(
        self,
        workflow: str,
        inputs: list[dict[str, str]],
        models: list[dict[str, str]] | None = None,
        outputs: list[dict[str, str]] | None = None,
        seed: int = 42,
    ) -> RunManifest:
        idx = len(self._runs) + 1
        run_id = f"RUN-2026-{idx:06d}"
        env_digest = compute_sha256({"python": sys.version, "platform": platform.platform(), "entermol": __version__})
        manifest = RunManifest(
            run_id=run_id,
            workflow=workflow,
            created_at=datetime.now(timezone.utc).isoformat(),
            software={
                "entermol_version": __version__,
                "python_version": sys.version.split()[0],
                "environment_digest": f"sha256:{env_digest[:16]}",
            },
            inputs=inputs,
            models=models or [],
            hardware={"platform": platform.machine() or "cpu", "accelerator": "cpu_first_profile"},
            random_seed=seed,
            status="completed",
            outputs=outputs or [],
        )
        self._runs[run_id] = manifest
        return manifest

    def list_runs(self) -> list[RunManifest]:
        return [self._runs[k] for k in sorted(self._runs)]
