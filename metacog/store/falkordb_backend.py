"""`FalkorDBBackend` — a `Memory`'s store on the FalkorDB graph stack
(FK·V1·M5 / FK1-13, Linear TAC2-1275, Paperclip TAC-3699).

Subclass of :class:`metacog.store.graph_backend.GraphBackend` with ``kind = "falkordb"``.
Writes and reads go through tachikoma's governed API (`/api/memory/points*`), which
persists records via tachikoma's `SyncGraphStore` onto FalkorDB (own `_snap` graph per
TAC-3419) and serves vector recall via `GraphStore.vector_search` (exact scan per K4).

All omni invariants (no edges, no hyperparameters, zero deletion) remain unchanged.
"""
from __future__ import annotations

from typing import Tuple

from metacog.store.graph_backend import (  # noqa: F401
    ENV_API,
    ENV_GRAPH_NAMESPACE,
    ENV_NAMESPACE,
    ENV_TIMEOUT,
    ENV_TOKEN,
    ENV_TOKEN_FILE,
    GraphBackend,
    StoreConflictError,
    scope_of,
    store_token,
)


class FalkorDBBackend(GraphBackend):
    """A store of the ontology on the FalkorDB graph stack, reached through tachikoma's API."""

    kind = "falkordb"

    @classmethod
    def _resolve_scope(cls, storage_path: str) -> Tuple[str, str]:
        return scope_of(storage_path)


__all__ = [
    "ENV_API",
    "ENV_GRAPH_NAMESPACE",
    "ENV_NAMESPACE",
    "ENV_TIMEOUT",
    "ENV_TOKEN",
    "ENV_TOKEN_FILE",
    "FalkorDBBackend",
    "GraphBackend",
    "StoreConflictError",
    "scope_of",
    "store_token",
]
