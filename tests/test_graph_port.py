"""Unit tests for the graph port, FalkorDBBackend, and dual-stack gate/oracle
(FK·V1·M5 / FK1-13, Linear TAC2-1275, Paperclip TAC-3699).
"""
from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from metacog import tachikoma_gate as gate
from metacog.store import (
    BACKENDS,
    GRAPH_STORES,
    FalkorDBBackend,
    FalkorDBGraphPort,
    GraphBackend,
    GraphReadPort,
    Neo4jBackend,
    Neo4jHttpGraphPort,
    StoreBackend,
    open_backend,
    open_graph_backend,
    open_graph_read_port,
)
from metacog.store.graph_port import build_cypher_header, format_cypher_value


# ── store backend selection & hierarchy ────────────────────────────────────

def test_falkordb_and_graph_backends_registered():
    assert set(BACKENDS) >= {"pickle", "neo4j", "falkordb", "graph"}
    assert GRAPH_STORES == frozenset({"neo4j", "falkordb", "graph"})
    assert issubclass(Neo4jBackend, GraphBackend)
    assert issubclass(FalkorDBBackend, GraphBackend)


@pytest.mark.parametrize("name,cls", [
    ("neo4j", Neo4jBackend),
    ("falkordb", FalkorDBBackend),
    ("graph", GraphBackend),
])
def test_open_backend_selects_graph_backend(monkeypatch, tmp_path, name, cls):
    monkeypatch.setenv("METACOG_STORE", name)
    monkeypatch.setenv("METACOG_GRAPH_NAMESPACE", "ns.test")
    monkeypatch.delenv("METACOG_NEO4J_NAMESPACE", raising=False)
    p = tmp_path / "alpha" / "memory.pkl"
    be = open_backend(str(p))
    assert isinstance(be, cls)
    assert isinstance(be, StoreBackend)
    assert be.kind == name
    assert be.context_path == "ns.test.alpha"
    assert be.location.startswith(f"{name}:")


def test_graph_namespace_falls_back_to_legacy_neo4j_namespace(monkeypatch, tmp_path):
    monkeypatch.delenv("METACOG_GRAPH_NAMESPACE", raising=False)
    monkeypatch.setenv("METACOG_NEO4J_NAMESPACE", "legacy.ns")
    be = FalkorDBBackend(str(tmp_path / "beta" / "memory.pkl"))
    assert be.context_path == "legacy.ns.beta"


def test_open_graph_backend_refuses_pickle():
    with pytest.raises(ValueError, match="graph store backend"):
        open_graph_backend(context_path="ctx", kind="pickle")


# ── gate served store & state modes ────────────────────────────────────────

@pytest.mark.parametrize("store", ["neo4j", "falkordb", "graph"])
def test_gate_accepts_both_graph_stores(monkeypatch, store):
    monkeypatch.setenv("METACOG_STORE", store)
    assert gate.require_served_store() == store


@pytest.mark.parametrize("bad", ["", "pickle", "sqlite"])
def test_gate_still_refuses_pickle_and_unknown(monkeypatch, bad):
    if bad:
        monkeypatch.setenv("METACOG_STORE", bad)
    else:
        monkeypatch.delenv("METACOG_STORE", raising=False)
    with pytest.raises(SystemExit):
        gate.require_served_store()


@pytest.mark.parametrize("mode", ["neo4j", "falkordb", "graph"])
def test_gate_state_mode_accepts_all_graph_modes(monkeypatch, mode):
    from metacog import journal_state_neo4j as js
    from metacog.journal import Journal

    seen = []

    class FakeState(Journal):
        def __init__(self, client):
            super().__init__(":memory:")
            seen.append((type(client), client.kind, client.context_path, client.account))

    monkeypatch.setattr(js, "Neo4jStateJournal", FakeState)
    monkeypatch.setenv(gate.STATE_ENV, mode)
    monkeypatch.delenv(gate.STATE_CONTEXTS_ENV, raising=False)
    assert gate.require_state_mode() == mode
    st = gate.state_journal_for("tachikoma.paradigm/accounts/alice")
    assert isinstance(st, FakeState)
    assert seen[0][1:] == (mode, "tachikoma.paradigm", "alice")


# ── GraphReadPort: Cypher formatting, Neo4j HTTP, FalkorDB RESP2 ───────────

def test_format_cypher_value_and_header():
    assert format_cypher_value(None) == "null"
    assert format_cypher_value(True) == "true"
    assert format_cypher_value(False) == "false"
    assert format_cypher_value(42) == "42"
    assert format_cypher_value(1.5) == "1.5"
    assert format_cypher_value("mem:a.b") == '"mem:a.b"'
    assert format_cypher_value(["x", 1]) == '["x", 1]'
    assert format_cypher_value({"k": "v"}) == '{k: "v"}'
    q = build_cypher_header("MATCH (n) WHERE n.id = $id RETURN n.id AS id", {"id": "p1"})
    assert q == 'CYPHER id="p1" MATCH (n) WHERE n.id = $id RETURN n.id AS id'
    assert build_cypher_header("RETURN 1 AS ok", {}) == "RETURN 1 AS ok"
    with pytest.raises(ValueError):
        format_cypher_value(float("nan"))
    with pytest.raises(ValueError):
        build_cypher_header("RETURN 1", {"bad-name": 1})


def test_open_graph_read_port_fail_closed():
    with pytest.raises(ValueError, match="unknown graph engine"):
        open_graph_read_port("unknown", url="http://127.0.0.1:1")
    with pytest.raises(ValueError):
        Neo4jHttpGraphPort("")
    with pytest.raises(ValueError):
        FalkorDBGraphPort("http://not-redis:6379")


def test_neo4j_http_graph_port_roundtrip():
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            length = int(self.headers.get("Content-Length", "0"))
            received["body"] = json.loads(self.rfile.read(length).decode())
            payload = json.dumps({
                "results": [{"columns": ["ctx"], "data": [{"row": ["ns.alpha"]}, {"row": ["ns.beta"]}]}],
                "errors": [],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port_num = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = open_graph_read_port("neo4j", url=f"http://127.0.0.1:{port_num}", user="u", password="p")
        assert isinstance(port, GraphReadPort)
        rows = port.execute_read("MATCH (n:Entity) WHERE n.id STARTS WITH $p RETURN n.context_path AS ctx", p="mem:")
        assert rows == [{"ctx": "ns.alpha"}, {"ctx": "ns.beta"}]
        assert received["path"] == "/db/neo4j/tx/commit"
        assert received["body"]["statements"][0]["parameters"] == {"p": "mem:"}
    finally:
        srv.shutdown()


def test_falkordb_graph_port_resp2_roundtrip():
    """Verify FalkorDBGraphPort encodes GRAPH.RO_QUERY + CYPHER params and parses RESP2."""
    captured = []

    def _read_resp_array(fp):
        head = fp.readline()
        assert head.startswith(b"*")
        n = int(head[1:-2])
        out = []
        for _ in range(n):
            bhead = fp.readline()
            assert bhead.startswith(b"$")
            ln = int(bhead[1:-2])
            data = fp.read(ln)
            assert fp.read(2) == b"\r\n"
            out.append(data.decode("utf-8"))
        return out

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port_num = srv.getsockname()[1]

    def serve_once():
        conn, _ = srv.accept()
        with conn:
            fp = conn.makefile("rb")
            cmd1 = _read_resp_array(fp)
            captured.append(cmd1)
            if cmd1[0] == "AUTH":
                conn.sendall(b"+OK\r\n")
                cmd2 = _read_resp_array(fp)
                captured.append(cmd2)
            # Reply: [ ["ctx"], [ ["ns.alpha"], ["ns.beta"] ], ["Cached execution: 0"] ]
            reply = (
                b"*3\r\n"
                b"*1\r\n$3\r\nctx\r\n"
                b"*2\r\n"
                b"*1\r\n$8\r\nns.alpha\r\n"
                b"*1\r\n$7\r\nns.beta\r\n"
                b"*1\r\n$19\r\nCached execution: 0\r\n"
            )
            conn.sendall(reply)

    t = threading.Thread(target=serve_once, daemon=True)
    t.start()
    try:
        port = open_graph_read_port(
            "falkordb",
            url=f"redis://:secret@127.0.0.1:{port_num}",
            graph_name="test_graph",
        )
        assert isinstance(port, GraphReadPort)
        assert isinstance(port, FalkorDBGraphPort)
        rows = port.execute_read(
            "MATCH (n:Entity) WHERE n.id STARTS WITH $p RETURN n.context_path AS ctx",
            p="mem:ns.",
        )
        assert rows == [{"ctx": "ns.alpha"}, {"ctx": "ns.beta"}]
        t.join(timeout=2)
        assert captured[0] == ["AUTH", "secret"]
        assert captured[1][0] == "GRAPH.RO_QUERY"
        assert captured[1][1] == "test_graph"
        assert captured[1][2] == 'CYPHER p="mem:ns." MATCH (n:Entity) WHERE n.id STARTS WITH $p RETURN n.context_path AS ctx'
        assert captured[1][3] == "TIMEOUT"
    finally:
        srv.close()


def test_storage_baseline_graph_factory_accepts_falkordb(monkeypatch, tmp_path):
    from benchmarks.storage_baseline import graph as bg

    monkeypatch.setenv("METACOG_STORE", "falkordb")
    monkeypatch.setattr("benchmarks.storage_baseline.harness.shared_models", lambda: (None, None))
    proxy = bg.factory(str(tmp_path), None)
    assert proxy is not None

    monkeypatch.setenv("METACOG_STORE", "pickle")
    with pytest.raises(SystemExit):
        bg.factory(str(tmp_path), None)
