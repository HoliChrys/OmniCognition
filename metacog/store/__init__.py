"""metacog.store — the storage interface of a `Memory` (OO·V2·M1 / FK·V1·M5).

`StoreBackend` (the protocol), `PickleBackend` (the one-file store, default),
`GraphBackend` (the ontology's records through tachikoma's graph-backed API),
`Neo4jBackend` (`METACOG_STORE=neo4j`), `FalkorDBBackend` (`METACOG_STORE=falkordb`),
`GraphReadPort` (`Neo4jHttpGraphPort` + `FalkorDBGraphPort`, common Cypher subset),
and `open_backend(storage_path)` (selection by `METACOG_STORE`).
"""
from __future__ import annotations

import os
from typing import Any, Dict, FrozenSet, Optional, Type

from metacog.store.base import (
    CorruptStoreError,
    StoreBackend,
    StoreNotFound,
    diff_points,
    point_fingerprint,
)
from metacog.store.falkordb_backend import FalkorDBBackend
from metacog.store.graph_backend import GraphBackend, StoreConflictError
from metacog.store.graph_port import (
    DEFAULT_FALKORDB_GRAPH,
    DEFAULT_NEO4J_DATABASE,
    GRAPH_ENGINES,
    FalkorDBGraphPort,
    GraphReadPort,
    Neo4jHttpGraphPort,
    open_graph_read_port,
)
from metacog.store.neo4j_backend import Neo4jBackend
from metacog.store.pickle_backend import PickleBackend

ENV = "METACOG_STORE"
DEFAULT = "pickle"

# name -> class taking the store's path. `neo4j`, `falkordb`, and `graph` all store
# governed records in tachikoma's ontology through its batch API (D6), backed on the
# API side by tachikoma's graph port (Neo4j or FalkorDB).
BACKENDS: Dict[str, Type] = {
    "pickle": PickleBackend,
    "neo4j": Neo4jBackend,
    "falkordb": FalkorDBBackend,
    "graph": GraphBackend,
}

GRAPH_STORES: FrozenSet[str] = frozenset({"neo4j", "falkordb", "graph"})


def backend_name() -> str:
    return (os.environ.get(ENV) or DEFAULT).strip().lower() or DEFAULT


def open_backend(storage_path: str) -> StoreBackend:
    """The backend `METACOG_STORE` names, for the store at `storage_path`.
    An unknown name raises (fail-closed) instead of falling back to a store
    the operator did not choose."""
    name = backend_name()
    cls = BACKENDS.get(name)
    if cls is None:
        raise ValueError(
            f"{ENV}={name!r} : no such store backend "
            f"(available : {', '.join(sorted(BACKENDS))})")
    return cls(storage_path)


def open_graph_backend(storage_path: Optional[str] = None, *,
                       kind: Optional[str] = None, **kwargs: Any) -> GraphBackend:
    """Open a graph-backed ontology store (`neo4j`, `falkordb`, or `graph`)."""
    name = (kind or backend_name()).strip().lower()
    if name not in GRAPH_STORES:
        raise ValueError(
            f"graph store backend {name!r} is not one of "
            f"{', '.join(sorted(GRAPH_STORES))}")
    cls = BACKENDS[name]
    return cls(storage_path, **kwargs)


__all__ = [
    "BACKENDS",
    "CorruptStoreError",
    "DEFAULT",
    "DEFAULT_FALKORDB_GRAPH",
    "DEFAULT_NEO4J_DATABASE",
    "ENV",
    "FalkorDBBackend",
    "FalkorDBGraphPort",
    "GRAPH_ENGINES",
    "GRAPH_STORES",
    "GraphBackend",
    "GraphReadPort",
    "Neo4jBackend",
    "Neo4jHttpGraphPort",
    "PickleBackend",
    "StoreBackend",
    "StoreConflictError",
    "StoreNotFound",
    "backend_name",
    "diff_points",
    "open_backend",
    "open_graph_backend",
    "open_graph_read_port",
    "point_fingerprint",
]
