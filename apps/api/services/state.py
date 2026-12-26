"""Singleton registry and run-manifest state holder for the FastAPI modular monolith."""
from __future__ import annotations

from functools import lru_cache

from entermol.agents.evidence.companion import EnterMolCompanion
from entermol.registry.artifacts.store import ArtifactManifestStore
from entermol.registry.publications.loader import ScientificRegistry


@lru_cache(maxsize=1)
def get_registry() -> ScientificRegistry:
    return ScientificRegistry.load()


@lru_cache(maxsize=1)
def get_companion() -> EnterMolCompanion:
    return EnterMolCompanion(get_registry())


@lru_cache(maxsize=1)
def get_run_store() -> ArtifactManifestStore:
    return ArtifactManifestStore()
