"""`Neo4jBackend` — a `Memory`'s store on the Neo4j graph stack (OO·V2·M3 / FK·V1·M5).

Subclass of :class:`metacog.store.graph_backend.GraphBackend` with ``kind = "neo4j"``.
All protocol, encoding, locking, and governed-API plumbing lives in `graph_backend.py`
so `Neo4jBackend` and `FalkorDBBackend` share one exact implementation.
"""
from __future__ import annotations

from typing import Tuple

from metacog.store.graph_backend import (  # noqa: F401 — re-exported for backward compat
    ENV_API,
    ENV_GRAPH_NAMESPACE,
    ENV_NAMESPACE,
    ENV_TIMEOUT,
    ENV_TOKEN,
    ENV_TOKEN_FILE,
    GraphBackend,
    KIND_TYPES,
    StoreConflictError,
    TYPE_KINDS,
    _LOCKS,
    _LOCKS_GUARD,
    _audit_out,
    _enum_value,
    _vec,
    _view_out,
    decode_observator,
    decode_point,
    decode_store,
    encode_observator,
    encode_point,
    encode_store,
    scope_of,
    store_token,
)


class Neo4jBackend(GraphBackend):
    """A store of the ontology on the Neo4j graph stack, reached through tachikoma's API."""

    kind = "neo4j"

    @classmethod
    def _resolve_scope(cls, storage_path: str) -> Tuple[str, str]:
        # Resolve through this module's `scope_of` binding so existing monkeypatches
        # of `metacog.store.neo4j_backend.scope_of` continue to take effect.
        return scope_of(storage_path)


__all__ = [
    "ENV_API",
    "ENV_GRAPH_NAMESPACE",
    "ENV_NAMESPACE",
    "ENV_TIMEOUT",
    "ENV_TOKEN",
    "ENV_TOKEN_FILE",
    "GraphBackend",
    "KIND_TYPES",
    "Neo4jBackend",
    "StoreConflictError",
    "TYPE_KINDS",
    "decode_observator",
    "decode_point",
    "decode_store",
    "encode_observator",
    "encode_point",
    "encode_store",
    "scope_of",
    "store_token",
]
