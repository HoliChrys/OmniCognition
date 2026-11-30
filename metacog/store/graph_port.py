"""Graph read port for omni — common Cypher subset over Neo4j and FalkorDB
(FK·V1·M5 / FK1-13, Linear TAC2-1275, Paperclip TAC-3699).

Mirrors tachikoma's graph port contract (`tachikoma.stateful.persistence.graph`):
callers write queries in the common Cypher subset (no `EXISTS {}`, `COUNT {}`,
`elementId()`, or `=~`) and talk to a `GraphReadPort` without branching on the
database engine.

Two adapters ship side by side:

* `Neo4jHttpGraphPort` — executes parameterized read queries against Neo4j's
  transactional HTTP endpoint (`/db/{database}/tx/commit`).
* `FalkorDBGraphPort` — executes parameterized read queries against FalkorDB
  via `GRAPH.RO_QUERY` over a self-contained RESP2 TCP client so omni carries
  no mandatory runtime dependency on `falkordb`.

NOTE (D6): omni's store mutations and recalls ALWAYS go through tachikoma's
governed API (`/api/memory/points*`), never directly to the graph database.
`GraphReadPort` is strictly READ-ONLY (verification, introspection, live
cross-engine test assertions).
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

GRAPH_ENGINES = frozenset({"neo4j", "falkordb"})
DEFAULT_FALKORDB_GRAPH = "tachikoma"
DEFAULT_NEO4J_DATABASE = "neo4j"
_PARAM_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@runtime_checkable
class GraphReadPort(Protocol):
    """Engine-agnostic read-only Cypher port (common Cypher subset)."""

    engine: str

    def execute_read(self, query: str, **params: Any) -> List[Dict[str, Any]]:
        """Run a parameterized read-only Cypher query and return row dicts."""
        ...

    def close(self) -> None:
        """Release any held connection resources."""
        ...


def format_cypher_value(value: Any) -> str:
    """Format a Python value as a FalkorDB `CYPHER` parameter literal."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float in Cypher parameter: {value!r}")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(format_cypher_value(v) for v in value) + "]"
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            key = str(k)
            if not _PARAM_KEY.fullmatch(key):
                raise ValueError(f"invalid Cypher map key: {key!r}")
            items.append(f"{key}: {format_cypher_value(v)}")
        return "{" + ", ".join(items) + "}"
    raise TypeError(f"unsupported Cypher parameter type: {type(value).__name__}")


def build_cypher_header(query: str, params: Dict[str, Any]) -> str:
    """Prefix a Cypher query with FalkorDB's `CYPHER k=v ...` header when needed."""
    if not params:
        return query
    parts = []
    for k, v in params.items():
        if not _PARAM_KEY.fullmatch(k):
            raise ValueError(f"invalid Cypher parameter name: {k!r}")
        parts.append(f"{k}={format_cypher_value(v)}")
    return "CYPHER " + " ".join(parts) + " " + query


class Neo4jHttpGraphPort:
    """Read-only `GraphReadPort` over Neo4j's transactional HTTP API."""

    engine = "neo4j"

    def __init__(self, http_url: str, *, user: str = "neo4j",
                 password: str = "", database: str = DEFAULT_NEO4J_DATABASE,
                 timeout: float = 30.0) -> None:
        url = (http_url or "").strip().rstrip("/")
        if not url:
            raise ValueError("Neo4jHttpGraphPort requires a non-empty http_url")
        self.http_url = url
        self.user = user or "neo4j"
        self.password = password or ""
        self.database = database or DEFAULT_NEO4J_DATABASE
        self.timeout = float(timeout)

    def execute_read(self, query: str, **params: Any) -> List[Dict[str, Any]]:
        creds = base64.b64encode(f"{self.user}:{self.password}".encode()).decode()
        payload = json.dumps({"statements": [
            {"statement": query, "parameters": params}]}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.http_url}/db/{self.database}/tx/commit",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Basic {creds}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if body.get("errors"):
            raise RuntimeError(f"Neo4j Cypher error: {body['errors']}")
        res = (body.get("results") or [{}])[0]
        cols = res.get("columns") or []
        return [dict(zip(cols, row["row"])) for row in (res.get("data") or [])]

    def close(self) -> None:
        return None


# ── minimal RESP2 client for FalkorDB GRAPH.RO_QUERY ───────────────────────

def _encode_resp_command(*parts: str) -> bytes:
    chunks = [f"*{len(parts)}\r\n".encode("ascii")]
    for part in parts:
        raw = part.encode("utf-8")
        chunks.append(f"${len(raw)}\r\n".encode("ascii"))
        chunks.append(raw + b"\r\n")
    return b"".join(chunks)


class _RespReader:
    """Minimal RESP2 stream parser over a buffered socket file."""

    def __init__(self, sock: socket.socket) -> None:
        self._fp = sock.makefile("rb")

    def _readline(self) -> bytes:
        line = self._fp.readline()
        if not line or not line.endswith(b"\r\n"):
            raise ConnectionError("unexpected EOF reading RESP2 reply from FalkorDB")
        return line[:-2]

    def read(self) -> Any:
        line = self._readline()
        if not line:
            raise ConnectionError("empty RESP2 frame from FalkorDB")
        prefix = line[:1]
        payload = line[1:]
        if prefix == b"+":
            return payload.decode("utf-8", errors="replace")
        if prefix == b"-":
            raise RuntimeError(f"FalkorDB error: {payload.decode('utf-8', errors='replace')}")
        if prefix == b":":
            return int(payload)
        if prefix == b"$":
            length = int(payload)
            if length < 0:
                return None
            data = self._fp.read(length)
            crlf = self._fp.read(2)
            if len(data) != length or crlf != b"\r\n":
                raise ConnectionError("truncated RESP2 bulk string from FalkorDB")
            return data.decode("utf-8", errors="replace")
        if prefix == b"*":
            count = int(payload)
            if count < 0:
                return None
            return [self.read() for _ in range(count)]
        raise RuntimeError(f"unsupported RESP2 frame prefix: {prefix!r}")

    def close(self) -> None:
        try:
            self._fp.close()
        except Exception:
            pass


def _parse_redis_url(url: str) -> Tuple[str, int, Optional[str], Optional[str]]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("redis", "rediss"):
        raise ValueError(f"FalkorDB URL must use redis:// scheme, got {url!r}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 6379
    username = urllib.parse.unquote(parsed.username) if parsed.username else None
    password = urllib.parse.unquote(parsed.password) if parsed.password else None
    return host, port, username, password


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, list):
        return [_normalize_scalar(v) for v in value]
    if isinstance(value, dict):
        return {_normalize_scalar(k): _normalize_scalar(v) for k, v in value.items()}
    return value


class FalkorDBGraphPort:
    """Read-only `GraphReadPort` over FalkorDB's `GRAPH.RO_QUERY`."""

    engine = "falkordb"

    def __init__(self, url: str, *, graph_name: str = DEFAULT_FALKORDB_GRAPH,
                 timeout: float = 30.0) -> None:
        raw_url = (url or "").strip()
        if not raw_url:
            raise ValueError("FalkorDBGraphPort requires a non-empty redis:// url")
        self.url = raw_url
        self.host, self.port, self.username, self.password = _parse_redis_url(raw_url)
        self.graph_name = (graph_name or DEFAULT_FALKORDB_GRAPH).strip()
        if not self.graph_name:
            raise ValueError("FalkorDBGraphPort requires a non-empty graph_name")
        self.timeout = float(timeout)

    def _execute_resp_ro_query(self, full_query: str) -> List[Dict[str, Any]]:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.settimeout(self.timeout)
        reader = _RespReader(sock)
        try:
            if self.password is not None:
                auth_cmd = (
                    _encode_resp_command("AUTH", self.username, self.password)
                    if self.username
                    else _encode_resp_command("AUTH", self.password)
                )
                sock.sendall(auth_cmd)
                reader.read()
            timeout_ms = str(max(1, int(self.timeout * 1000)))
            cmd = _encode_resp_command(
                "GRAPH.RO_QUERY", self.graph_name, full_query, "TIMEOUT", timeout_ms
            )
            sock.sendall(cmd)
            reply = reader.read()
        finally:
            reader.close()
            try:
                sock.close()
            except Exception:
                pass
        if not isinstance(reply, list) or len(reply) < 2:
            return []
        headers = [_normalize_scalar(h) for h in (reply[0] or [])]
        rows = reply[1] or []
        return [
            {col: _normalize_scalar(val) for col, val in zip(headers, row)}
            for row in rows
        ]

    def execute_read(self, query: str, **params: Any) -> List[Dict[str, Any]]:
        full_query = build_cypher_header(query, params)
        return self._execute_resp_ro_query(full_query)

    def close(self) -> None:
        return None


def open_graph_read_port(
    engine: str,
    *,
    url: str,
    graph_name: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    database: Optional[str] = None,
    timeout: float = 30.0,
) -> GraphReadPort:
    """Open a read-only `GraphReadPort` for `neo4j` or `falkordb` (fail-closed)."""
    name = (engine or "").strip().lower()
    if name == "neo4j":
        return Neo4jHttpGraphPort(
            url,
            user=user if user is not None else os.environ.get("NEO4J_USER", "neo4j"),
            password=password if password is not None else os.environ.get("NEO4J_PASSWORD", ""),
            database=database or DEFAULT_NEO4J_DATABASE,
            timeout=timeout,
        )
    if name == "falkordb":
        return FalkorDBGraphPort(
            url,
            graph_name=graph_name or os.environ.get("FALKORDB_GRAPH", DEFAULT_FALKORDB_GRAPH),
            timeout=timeout,
        )
    raise ValueError(
        f"unknown graph engine {engine!r} (available: {', '.join(sorted(GRAPH_ENGINES))})"
    )


__all__ = [
    "DEFAULT_FALKORDB_GRAPH",
    "DEFAULT_NEO4J_DATABASE",
    "FalkorDBGraphPort",
    "GRAPH_ENGINES",
    "GraphReadPort",
    "Neo4jHttpGraphPort",
    "build_cypher_header",
    "format_cypher_value",
    "open_graph_read_port",
]
