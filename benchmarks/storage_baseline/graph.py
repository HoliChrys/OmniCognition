"""The storage-baseline oracle on the graph port — Neo4j and FalkorDB
(FK·V1·M5 / FK1-14, Linear TAC2-1276, Paperclip TAC-3699).

Thin engine-agnostic entry point over `benchmarks.storage_baseline.neo4j`, supporting
`--backend neo4j|falkordb|graph` for `migrate` and `METACOG_STORE=neo4j|falkordb|graph`
for `factory`.

    python -m benchmarks.storage_baseline.graph migrate --backend falkordb \
        --work W --namespace fk14.r1 --api http://127.0.0.1:18102 \
        --token-file T --account-tokens D
    METACOG_STORE=falkordb METACOG_GRAPH_NAMESPACE=fk14.r1 TACHIKOMA_API_URL=… \
    OMNI_STORE_TOKEN_FILE=T OMNI_ORACLE_ACCOUNT_TOKENS=D \
        python -m benchmarks.storage_baseline.run --work W --out O \
        --memory-factory benchmarks.storage_baseline.graph:factory
"""
from __future__ import annotations

import sys

from benchmarks.storage_baseline.neo4j import (  # noqa: F401
    ENV_ACCOUNT_TOKENS,
    factory,
    main,
    migrate,
)

__all__ = ["ENV_ACCOUNT_TOKENS", "factory", "main", "migrate"]

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
