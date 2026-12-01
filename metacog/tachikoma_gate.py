"""The TACHIKOMA GATE — one omni memory PER CONTEXT, served behind a header.

OmniCognition was born single-tenant: one app, one `Memory`, one store. Tachikoma
is multi-context — each context (`tachikoma.paralelle.GenAI`, `global`, …) has
its OWN long-term memory, and the app proxy (`/api/memory`) says which one it
serves through the `x-tachikoma-context` header. Same contract as mnema, so the
tachikoma memory plugin can bind either engine without knowing the motor.

THREE PIECES, NONE OF THEM TOUCHES THE TOOLS:

1. `ContextualMemory` — a PROXY whose every attribute access resolves the
   `Memory` instance of the current context (a contextvar). The ~40 tools of
   `mcp_server` close over `memory` with no context parameter: they call
   `memory.ingest(...)`, and the proxy picks — ON EVERY CALL — the memory of
   the context that is speaking. Zero changes in `mcp_server.py`: the
   `memory=` parameter of `build_app` already exists to inject a populated
   memory; we inject ours.

2. The Starlette middleware — reads `x-tachikoma-context` from EVERY HTTP
   request and sets the contextvar. No header: 400, like mnema ("en HTTP le
   contexte est obligatoire") — fail-closed, never a default memory that would
   mix contexts. Then THE ACL, once per MCP session (8.) (`authorize`, mnema's
   `acl.authorize_read` ported): WHO (`/api/auth/me`), the context EXISTS
   (`/api/hierarchy/<ctx>` — else `_resolve` would `makedirs` a memory under
   any name), and MAY READ it (`/api/acl/check`). Measured before (TAC-214):
   a token with rights on GenAI only wrote into `demo.sandbox.alice`, HTTP 200.

3. The PER-CONTEXT DEEPWIKI — the `notes/` folder of the tachikoma context IS
   its wiki: every `.md` is ingested (`import_okf` for the doc, `ingest` for
   its content point), its refs linked into the RAG. The wiki lives where the
   notes already live — not in a parallel store that would drift. It is
   REFRESHED, not photographed (TAC-938): once per request the folder is
   compared with what was ingested (mtime + size per note), so a note added,
   corrected or deleted is reflected WITHOUT a restart. `ingest_notes()` is
   the explicit form, and its report says what the folder holds — including
   "this context has no notes", never an empty list read as an outage.
   ONLY THE CONTEXT'S OWN NOTES (TAC-936, rule C3): inheritance is served AT
   QUERY TIME by the caller, which asks each ancestor's memory in turn
   (`memory_engines.recall_inherited` in tachikoma) — never copied here.

4. THE ACCOUNT (TAC-213, TAC-274) — the right to read is the ACCOUNT's, and
   the account comes from the TOKEN, not from the header. Board rule: « un
   agent de salon sous son propre compte ne lit que son compte ».
   - A LOBBY MEMBER's token (tachikoma's `mint-lobby-member-token`, scope
     `lobby`, its `user_id` the member's id) is ALWAYS served its own memory,
     `<storage_root>/<ctx>/accounts/<user_id>/memory.pkl` — header absent or
     naming itself, same memory. Measured before (TAC-262): a member token
     sent without `x-tachikoma-account` was served the context memory and
     read the manager's facts; isolation only held if the caller restricted
     itself. The scope is read from the token's own payload, and only AFTER
     `/api/auth/me` accepted that very token: the authority checked the
     signature, which covers the scopes.
   - Any other token — the context's own account (the manager's, the one
     a lobby turn and an agent token run under) and a human the ACL lets
     read the context through `/api/memory` — is served the context memory
     by default, as before. It may still narrow itself to its own `user_id`.
     The member is told apart by its TOKEN's scope, not by comparing its
     `user_id` to the context account: omni cannot resolve that account
     (`tachi-ctx-user` lives in tachikoma), and a human's `user_id` is not
     it either.
   - A header naming ANOTHER account than the token's is a 403, both ways:
     a member naming the context (or its manager), a manager naming a
     member. One narrows to oneself, never borrows another account.
   What a narrow account ingests is ALSO filed in the context memory, tagged
   `account:<user_id>` with the EXACT case of the id — the same name as its
   folder (`accounts/tachikoma-GenAI-archiviste`, never a lowercased twin).
   Tag reads (`metacog.tags.match_tag`) compare case-insensitively, so the
   lowercased tags an older gate wrote are still found: no migration. Mirrored:
   `ingest` (and `remember`, which delegates to it). Other writes of a narrow
   account stay in its own memory — the safe direction (the manager sees
   less, nobody sees more).
   A narrow account's RECALL also reads the context's NOTES — the shared
   corpus, never another account's facts nor the manager's (TAC-345,
   decision A of TAC-344). What is a note is the gate's to say: the points
   `_refresh_notes` read in the folder (`_note_marks`), never a tag or an id
   a writer chose. See `_member_retrieve`.

5. THE MODELS ARE THE PROCESS'S, NOT THE CONTEXT'S (TAC-237) — every
   `Memory` of the gate shares ONE encoder and ONE reranker (`models()`). They
   hold no per-context state. Measured before: each context and each narrow
   account built its own pair, ~2.0 GB of ONNX sessions per key, never freed
   — omni idled at 7.16 GB. The pair is loaded ONCE, in a worker thread by the
   middleware, so the event loop never freezes for the 4-10 s of the load.

6. ONE SESSION, ONE CONTEXT (TAC-934) — an MCP session runs every call under
   the context of the `initialize` that opened it (its server task copied
   that request's contextvars). The gate binds each session id to its
   (context, account) and refuses (409) a call whose headers name another
   pair: the header and the memory served can never disagree. The four
   isolation lanes (recall, capture, wiki, index) are pinned end to end in
   `tests/test_context_isolation.py`.

7. A RECALL CLIMBS ITS CHAIN READ-ONLY (TAC-272) — tachikoma asks each
   ancestor stage with `x-tachikoma-recall-for: <asked ctx>`. The ACL is then
   asked about the ASKED context (its rights only descend, so `read` on a child
   never reached its parents), the stage must be a strict ancestor of it, and
   only the handshake, `tools/list` and the recall/search tools pass — any
   write under the header is a 403. The account check stays per stage.

8. ONE AUTHORIZATION PER SESSION (TAC-299) — the ACL is asked at the
   `initialize`, and its yes is kept on the session binding: a later request
   of the SAME session, with the SAME bearer (compared by SHA-256, never
   stored in clear), context and account, is served on it. Any difference is
   a full check again. Measured before: a `remote_mcp` call cost three ACL
   rounds (initialize, notification, tools/call), each up to
   `OMNI_ACL_TIMEOUT` (30 s), inside the 60 s the lobby grants the whole.
   Only a yes is kept — a 401/403/503 never is — and it dies with the
   session (DELETE, or eviction past `_SessionBindings.BOUND`): no TTL.
   The yes is kept with the context it was GIVEN on (the asked one under
   `x-tachikoma-recall-for`, 7.): a read-only yes never serves a request
   without the header, nor one asked for another context.

Storage: `<storage_root>/<ctx>/memory.pkl` — one memory per context, isolated,
persistent. `global` and `tachikoma.paralelle.GenAI` share NOTHING by accident.
Context and account names are VALIDATED before any path is built or any ACL
call leaves (fail-closed): a name carrying `/` or `..` would otherwise create
folders anywhere (measured: `contexts/tachikoma/paralelle/GenAI/`, nested).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import stat
import threading
from contextvars import ContextVar
from typing import Any, NamedTuple, Optional

#: The contextvar of the served context. Set by the middleware, read by the proxy.
_current_ctx: ContextVar[str] = ContextVar("tachikoma_context", default="")

#: The contextvar of the caller's NARROW account ("" = the context's own).
_current_account: ContextVar[str] = ContextVar("tachikoma_account", default="")

#: The number of HTTP requests the middleware let through (TAC-938): the
#: notes folder is re-read once per request, not once per attribute access of
#: the proxy. NOT a contextvar: a tool call runs in its MCP session's task,
#: whose contextvars were copied at `initialize` (TAC-934) — a per-request
#: contextvar would freeze the wiki for the whole session (measured by
#: `test_a_note_added_mid_session_is_listed_in_that_session`). 0 = no request
#: yet (library use): every access re-reads.
_requests_seen = 0

#: The root of the tachikoma context hierarchy — every ancestor chain ends
#: there. It sits ABOVE the tree root: its notes folder is the `notes/` of the
#: notes_root's PARENT, never the tree root's own (see `notes_folder`).
ROOT_CONTEXT = "global"

#: The header tachikoma sends — same value as mnema's `CTX_HEADER`, taken
#: verbatim so a proxy never speaks a dialect the server does not listen to.
CTX_HEADER = "x-tachikoma-context"

#: The account the caller operates under (TAC-213). Absent = the context's.
ACCOUNT_HEADER = "x-tachikoma-account"

#: The context a recall was ASKED for, sent on each ANCESTOR stage of its
#: inheritance chain (TAC-272, rule C3). Under it, `read` on the asked context
#: is enough to READ an ancestor's memory — the ACL's SUB_RESOURCE rights only
#: descend, so a per-stage check stopped a non-admin's chain at `global`. The
#: stage must be a strict ancestor of the asked context, and only the methods
#: below pass: never a write.
RECALL_FOR_HEADER = "x-tachikoma-recall-for"

#: What a recall stage needs: the handshake, the listing, the recall/search tools.
_RECALL_FOR_METHODS = frozenset({"initialize", "notifications/initialized", "tools/list"})
_RECALL_FOR_TOOLS = frozenset({"recall", "retrieve", "search_nodes"})

#: A tachikoma context name: dotted segments, no `/`, no empty segment — so no
#: `..` and no absolute path can ever reach `os.path.join`.
_CTX_NAME = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*")

#: An account id (user or agent id, e-mail-like ids included): ONE path
#: component — no `/`, never starting with a dot, no `..`.
_ACCOUNT_NAME = re.compile(r"[A-Za-z0-9_@-][A-Za-z0-9_.@-]*")


def valid_context_name(name: str) -> bool:
    """True when `name` is a context name safe to use as a storage path."""
    return bool(name) and _CTX_NAME.fullmatch(name) is not None


def valid_account_name(name: str) -> bool:
    """True when `name` is an account id safe to use as ONE path component."""
    return (bool(name) and _ACCOUNT_NAME.fullmatch(name) is not None
            and ".." not in name)


def notes_folder(notes_root: str, ctx: str) -> Optional[str]:
    """THE MAPPING dotted context name → its `notes/` folder (TAC-938).

    ONE rule, no existence cascade — the folder need not exist (an absent
    folder is a context WITHOUT notes, said as such, never another folder
    tried in its place):

    - `notes_root` is the folder of the TREE ROOT context, named by its last
      path component. Deployed: `/opt/tachikoma-fs/global/tachikoma` → the
      tree root is `tachikoma`.
    - the tree root (`tachikoma`) → `<notes_root>/notes`.
    - the hierarchy root (`global`, above the tree root) → the `notes/` of
      the notes_root's PARENT folder. Deployed:
      `/opt/tachikoma-fs/global/notes` — the FUSE layout already names
      `global` as the parent of `tachikoma` (TAC-329 / TAC-330). The two
      roots NEVER read the same folder: a recall of `tachikoma` climbs to
      `global`, and one shared folder served every note twice. Absent, it
      is a `global` without notes — never `<notes_root>/notes` in its place.
    - a descendant `tachikoma.paralelle.GenAI` →
      `<notes_root>/paralelle/GenAI/notes` — the dots are the slashes, and
      the first segment IS the root folder, never repeated in the path.
    - a context of ANOTHER tree (`iso-alpha.child`, `demo.sandbox.alice`)
      lives in its own folder UNDER the notes root, every segment kept:
      `<notes_root>/iso-alpha/child/notes` (TAC-934's layout, C3's second
      candidate). The rule is chosen by the NAME, never by which folder
      happens to exist.
    - an invalid name → None: no path is ever built from it.
    """
    if not notes_root or not valid_context_name(ctx):
        return None
    root = os.path.normpath(os.path.expanduser(notes_root))
    tree = os.path.basename(root)
    if ctx == ROOT_CONTEXT:
        return os.path.join(os.path.dirname(root), "notes")
    if ctx == tree:
        return os.path.join(root, "notes")
    head, _, rest = ctx.partition(".")
    if head == tree:
        return os.path.join(root, *rest.split("."), "notes")
    return os.path.join(root, *ctx.split("."), "notes")

# ── THE ACL — who may read which memory (mnema's `acl.py`, ported) ──────────
#
# omni replaced mnema and kept its header but not its ACL: the gate checked the
# header's PRESENCE, nothing else (TAC-214). The router (`/api/memory`) does no
# authorization by design — "l'autorisation est celle du MOTEUR" — and forwards
# the bearer token for exactly this. Same three questions, same sources, same
# fail-closed answers as mnema: the policy is tachikoma's, not re-invented here.

_API = os.environ.get("TACHIKOMA_API_URL", "http://127.0.0.1:8000").rstrip("/")

# NO COMMON NOTEBOOK (TAC-936, rule C3). mnema's `general` — readable by any
# valid token, outside the hierarchy — was the one name that escaped
# authorization (`MNEMA_GENERAL_CTX`). It is gone: a recall climbs ctx → its
# ancestors → `global`, nothing beside the chain. What everyone must read is
# written in `global`. `general` is now an ordinary name: no hierarchy entry,
# so the existence check refuses it like any unknown context.

#: 30 s, mnema's measured ceiling: warm the check costs ~13 ms, but the first
#: rights resolution of a fresh API was measured at 17.8 s. A timeout yields a
#: REFUSAL (fail-closed) — too short protects no one, it lies.
_ACL_TIMEOUT = float(os.environ.get("OMNI_ACL_TIMEOUT", "30"))


class Denied(PermissionError):
    """An authorization refusal. ALWAYS carries the reason and the HTTP code."""

    def __init__(self, reason: str, status: int = 403):
        super().__init__(reason)
        self.status = status


def _api(path: str, token: str, payload: Optional[dict] = None) -> tuple[int, Any]:
    """One call to the tachikoma API with the caller's token. (code, json)."""
    import json
    import urllib.error
    import urllib.request

    headers = {"Authorization": f"Bearer {token}"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{_API}{path}", data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=_ACL_TIMEOUT) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        return e.code, None
    except OSError as e:
        raise Denied(f"ACL injoignable ({_API}) : {e}", 503) from e


def authorize(token: str, ctx: str) -> str:
    """The `user_id` if the token's bearer may READ the memory of `ctx`.

    Raises `Denied` otherwise — no fallback, no default context. Serving the
    wrong memory in silence is worse than refusing. Writes go through the same
    check, exactly like mnema (it gated every tool on `read`).
    """
    if not token:
        raise Denied("aucun jeton fourni", 401)
    # 1. WHO — never decode the token ourselves: the authority checks the signature.
    code, body = _api("/api/auth/me", token)
    if code != 200 or not isinstance(body, dict) or not body.get("user_id"):
        raise Denied(f"jeton rejeté par l'ACL (HTTP {code})", 401)
    user = str(body["user_id"])

    # 2. WHERE — existence FIRST, it is a guard: `_resolve` does `os.makedirs`,
    # so an authorized unknown name would GIVE BIRTH to a memory (measured:
    # `contexts/contexte.inconnu.personne/`, 2026-09-18). `quote(safe="")`: the
    # name comes from the caller — `../x` must not leave the route.
    #
    # The hierarchy answers 404 both to an unknown name AND to a caller who
    # cannot reach the context — deliberately, a 403 would confirm the name.
    # With the caller's token we cannot tell them apart, so a 404 is only
    # called absent when the ACL says the caller WOULD read it (an admin, or
    # a grant on the name): then nothing is hidden from them. Otherwise the
    # refusal names both cases — never "n'existe pas" without knowing it.
    import urllib.parse
    code, _ = _api(f"/api/hierarchy/{urllib.parse.quote(ctx, safe='')}", token)
    if code == 404:
        try:
            code, body = _api("/api/acl/check", token,
                              {"user": user, "action": "read", "resource": ctx})
        except Denied:
            code, body = None, None
        if code == 200 and isinstance(body, dict) and body.get("allowed") is True:
            raise Denied(f"le contexte {ctx!r} n'existe pas")
        raise Denied(f"contexte {ctx!r} inexistant ou non accordé à {user!r}")
    if code != 200:
        # We could NOT ASK: refuse (fail-closed), but never call an outage a fact.
        raise Denied(f"impossible de vérifier le contexte {ctx!r} : l'API a rendu "
                     f"HTTP {code} — panne en amont, refus par prudence", 503)

    # 3. WHAT — ask the ACL; the resource is the BARE context name (mnema measured
    # that `ctx:<name>` only "works" for admins through the bypass).
    code, body = _api("/api/acl/check", token,
                      {"user": user, "action": "read", "resource": ctx})
    if code != 200 or not isinstance(body, dict):
        raise Denied(f"contrôle d'accès indisponible pour {user!r} (HTTP {code})", 503)
    if body.get("allowed") is True:
        return user
    raise Denied(f"contexte {ctx!r} non accordé à {user!r} (pas de 'read')")


def is_strict_ancestor(stage: str, ctx: str) -> bool:
    """`stage` is above `ctx` in its chain: a dotted prefix of it, or `global`.

    The chain of tachikoma's `credential_inheritance.ancestor_chain`
    (`a.b.c` → `a.b`, `a`, `global`) — never a sibling, a child, or `ctx`.
    """
    return stage != ctx and (stage == "global" or ctx.startswith(stage + "."))


#: MCP protocol/listing JSON-RPC methods that never touch `ContextualMemory` or
#: the ONNX models (TAC-3779): handshake, tool listing, keepalive. Keeping
#: `warm` off them prevents `GET /api/memory/tools` from paying the cold ONNX
#: model load (~7-14 s) on an idle or freshly started gate.
_NO_WARM_METHODS = frozenset({
    "initialize",
    "notifications/initialized",
    "tools/list",
    "ping",
    "resources/list",
    "prompts/list",
})


def needs_warm(method: str, body: bytes) -> bool:
    """True when the request may run a tool that uses the ONNX models.

    Pure MCP handshake/listing/keepalive POSTs and non-POST requests (such as
    session `DELETE`) never touch `ContextualMemory` and return False. Empty or
    unreadable POST bodies stay True (fail-safe: warm off the event loop).
    """
    if method != "POST":
        return False
    if not body or not body.strip():
        return True
    import json
    try:
        payload = json.loads(body)
    except ValueError:
        return True
    messages = payload if isinstance(payload, list) else [payload]
    if not messages:
        return True
    for m in messages:
        if not isinstance(m, dict) or m.get("method") not in _NO_WARM_METHODS:
            return True
    return False


def recall_for_refusal(body: bytes) -> str:
    """"" when every JSON-RPC message of `body` only READS, else what is refused."""
    import json
    try:
        payload = json.loads(body or b"null")
    except ValueError:
        return "un corps illisible"
    messages = payload if isinstance(payload, list) else [payload]
    if not messages:
        return "un lot vide"
    for m in messages:
        method = m.get("method") if isinstance(m, dict) else None
        if method in _RECALL_FOR_METHODS:
            continue
        if method == "tools/call":
            params = m.get("params")
            name = params.get("name") if isinstance(params, dict) else None
            if name in _RECALL_FOR_TOOLS:
                continue
            return f"l'outil {name!r}"
        return f"la méthode {method!r}"
    return ""


def _bearer(headers: Any) -> str:
    auth = headers.get("authorization") or ""
    return auth[7:].strip() if auth[:7].lower() == "bearer " else ""


def _token_digest(token: str) -> bytes:
    """What the gate keeps of a bearer: its SHA-256, never the token itself."""
    return hashlib.sha256(token.encode()).digest()


#: The scope tachikoma's `mint-lobby-member-token` stamps on a lobby member's
#: token (TAC-241): `["ctx:<ctx>", "agent", "lobby"]`.
LOBBY_SCOPE = "lobby"


def token_scopes(token: str) -> list[str]:
    """The scopes a tachikoma token carries, read from its own payload.

    A tachikoma token is base64 JSON (`TokenManager.serialize_token`); its
    signature covers `scopes`. Only meaningful for a token `/api/auth/me` has
    ALREADY accepted — WHO stays the authority's answer, never ours. Anything
    that does not decode carries no scope: `[]`.
    """
    import base64
    import binascii
    import json

    try:
        data = json.loads(base64.b64decode(token, validate=True))
    except (binascii.Error, ValueError):
        return []
    scopes = data.get("scopes") if isinstance(data, dict) else None
    if not isinstance(scopes, list):
        return []
    return [s for s in scopes if isinstance(s, str)]


class ContextualMemory:
    """A delegate: every call goes to the `Memory` of the current context.

    `build_app(memory=…)` attaches THIS object to the tools; they do
    `memory.ingest(…)` and the attribute is resolved HERE, through
    `__getattr__`, toward the instance of the context. Instances are created
    lazily (first access) and kept: startup only pays for the contexts served.

    ATTRIBUTES SET (`memory.x = …`) go through to the active instance —
    `build_app` itself sets some (`recency_weight`) right after injection: a
    proxy that swallowed them would break the ACT-R levers without a single
    engine test noticing.
    """

    def __init__(self, storage_root: str, notes_root: Optional[str] = None):
        self._root = os.path.expanduser(storage_root)
        #: The root of tachikoma contexts — where each `notes/` folder lives.
        self._notes_root = os.path.expanduser(notes_root) if notes_root else None
        self._memories: dict[str, Any] = {}
        #: ctx → {doc_id: (mtime_ns, size)} of the notes as last ingested.
        #: In memory only: after a restart the first read compares with the
        #: STORE (content-addressed point ids), so nothing is re-ingested twice.
        self._notes_seen: dict[str, dict[str, tuple[int, int]]] = {}
        #: ctx → the REAL path of its notes folder, as resolved by the last
        #: pass that read it (TAC-255). Deployed, `notes/` is a FUSE link to
        #: the local disk, and the FUSE answers ENOENT for it while its
        #: backend is down: only the real path can CONFIRM an absence.
        #: In memory only — unknown after a restart (see `_scan_notes`).
        self._notes_real: dict[str, str] = {}
        #: ctx → {doc_id: (point id, sha256 of the body READ FROM THE FILE)}
        #: of the note content points this gate ingested or recognised
        #: (TAC-345). THE NOTE MARK a lobby member is served by: only
        #: `_refresh_notes` writes it, from the folder itself — a tag, an id
        #: or a source `notes:…` is the caller's to choose, this is not.
        #: In memory only: rebuilt by the first pass after a restart, which
        #: reads every note (no fingerprints yet). Until then, no note.
        self._note_marks: dict[str, dict[str, tuple[str, str]]] = {}
        #: contexts whose inherited note copies (pre-C3) were purged.
        self._inherited_purged: set[str] = set()
        #: ctx → the request number of its last notes check (once per request).
        self._notes_checked: dict[str, int] = {}
        #: THE encoder and THE reranker of the gate (TAC-237), loaded once.
        self._models: Optional[tuple[Any, Any]] = None
        self._models_lock = threading.Lock()
        #: key → the lock that makes its `Memory` be born ONCE (TAC-228).
        #: Per key: the first access of one context never waits on another's.
        self._key_locks: dict[str, threading.Lock] = {}
        self._key_locks_lock = threading.Lock()

    # ── the models: ONE pair per gate, shared by every memory ───────────
    def models(self) -> tuple[Any, Any]:
        """`(encoder, reranker)` — built on first call, then shared.

        Every `Memory` of the gate gets THESE instances: the encoder maps a
        text to its vector and the reranker a (query, doc) pair to its score,
        whatever the context — their memo caches are context-free too.
        Measured before (TAC-237): one pair per context AND per narrow
        account, encoder +640 MB, reranker +1.33 GB, never released.

        Locked: the middleware loads them in a worker thread while a tool on
        the event loop may ask for them — one load, never two.
        """
        with self._models_lock:
            if self._models is None:
                from metacog.defaults import make_encoder, make_reranker
                self._models = (make_encoder(), make_reranker())
            return self._models

    # ── resolution ────────────────────────────────────────────────────
    def _ctx_name(self) -> str:
        name = _current_ctx.get().strip()
        if not name:
            raise RuntimeError(
                "no context served — the x-tachikoma-context header is "
                "mandatory (fail-closed, like mnema)")
        if not valid_context_name(name):
            raise RuntimeError(f"invalid context name {name!r} — refused "
                               "(fail-closed: no path is built from it)")
        return name

    def _account_name(self, ctx: str) -> str:
        """The NARROW account of the caller, or "" when it is the context's."""
        account = _current_account.get().strip()
        if not account or account == ctx:
            return ""
        if not valid_account_name(account):
            raise RuntimeError(f"invalid account name {account!r} — refused")
        return account

    def _memory_at(self, key: str) -> Any:
        """The `Memory` stored under `<root>/<key>/`, created on first use.

        ONE instance per key, whatever the concurrency (TAC-228). Measured
        before: 20 concurrent `remember` at the first access of a context
        built several `Memory` for it, one kept in the cache — the orphans
        still wrote the same `memory.pkl`, and since the merge-on-save (C2)
        each fact landed TWICE (+40 for 20). Double-checked under a lock PER
        KEY: the creation of one context never serialises another's.
        """
        m = self._memories.get(key)
        if m is not None:
            return m
        with self._key_locks_lock:
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:
            m = self._memories.get(key)
            if m is None:
                m = self._new_memory(key)
                self._memories[key] = m
        return m

    def _new_memory(self, key: str) -> Any:
        from metacog.memory import Memory

        path = os.path.join(self._root, key, "memory.pkl")
        # Belt and braces after the name validation: the store never
        # leaves the root, whatever reached here.
        root = os.path.realpath(self._root)
        if not os.path.realpath(path).startswith(root + os.sep):
            raise RuntimeError(f"store {key!r} escapes the storage root")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        encoder, reranker = self.models()
        journal = journal_for(key, path)
        m = Memory(storage_path=path, journal_path="auto", journal=journal,
                   encoder=encoder, reranker=reranker)
        if require_state_mode() in GRAPH_STATE_MODES and _listed(STATE_CONTEXTS_ENV, key):
            m.reindex_tags()            # the tag index is the points', never stored
        return m

    def _context_memory(self) -> Any:
        """The memory of the context ITSELF — its account's, the manager's."""
        name = self._ctx_name()
        m = self._memory_at(name)
        # THE DEEPWIKI IS CHECKED ONCE PER REQUEST (TAC-938), not once per
        # process: a note added or corrected after the first access used to
        # stay out — or stale — until the `[omni]` process restarted. The
        # check is a stat of the folder; only a changed note costs an ingest.
        seq = _requests_seen
        if not seq or self._notes_checked.get(name) != seq:
            self._notes_checked[name] = seq
            self._refresh_notes(name, m)
        return m

    def ingest_notes(self) -> dict:
        """The CONTRACT operation `ingest_notes(ctx)` — the served context's
        notes re-read NOW, and the report of what the folder holds.

        A REAL method (not delegated): the MCP tool `ingest_notes` finds it on
        the proxy's class; a bare `Memory` has none and says "unsupported".
        """
        name = self._ctx_name()
        m = self._memory_at(name)
        self._notes_checked[name] = _requests_seen
        return self._refresh_notes(name, m)

    def _resolve(self) -> Any:
        """The memory the caller READS: its account's, under its context.

        The context's own account gets the context memory (deepwiki
        included). A narrow account gets its own memory — no other account's
        facts, not the manager's: it reads what its account wrote. Its RECALL
        (`retrieve`, `abstains`) also reads the context's notes, and only
        them (TAC-345, see `_member_retrieve`).
        """
        name = self._ctx_name()
        account = self._account_name(name)
        if not account:
            return self._context_memory()
        return self._memory_at(os.path.join(name, "accounts", account))

    # ── the deepwiki: the context's OWN notes, kept in step with the folder ──
    #
    # TWO INGESTIONS PER NOTE, TWO ROLES — both kept, deliberately (TAC-938
    # names them so no engine silently does only one):
    #   1. the DOC — `import_okf(doc_id, body)`: frontmatter, refs, the
    #      `wiki_list` / `wiki_doc` / `wiki_where` surface. Lives in the journal.
    #   2. the CONTENT — `ingest(body)` as a RAG point. Measured gap: retrieve /
    #      walk never saw the notes (docs live in the journal, the RAG indexes
    #      points) — without it a question whose answer is IN a note returns
    #      empty. Its id CITES the note: `<doc_id>#<sha256[:12] of the body>`,
    #      so a recall hit names the `notes:*` doc it came from, and the id
    #      itself tells whether the store holds the CURRENT version.
    #
    # ONLY THE CONTEXT'S OWN NOTES: inheritance is served at query time by the
    # caller (TAC-936 / C3), never copied here.

    def _refresh_notes(self, ctx: str, m: Any) -> dict:
        """Bring the context's deepwiki in step with its `notes/` folder.

        - a note ADDED is ingested (doc + content point);
        - a note CORRECTED is re-ingested and every older content point of it
          is soft-forgotten (`forget_node`, superseded by the new one) — the
          old version is no longer retrievable;
        - a note DELETED leaves the wiki (doc removed) and its points are
          soft-forgotten.

        Cheap when nothing moved: one stat per note, compared with the
        fingerprints (mtime_ns, size) of the last pass. After a restart there
        are no fingerprints: the store is the reference (content-addressed
        ids), so an unchanged note is recognised, not re-ingested.

        Returns the REPORT — `state` says what the folder is:
        `ok` (notes indexed), `no_notes` (the folder is absent or holds no
        `.md`: this context HAS no notes), `outside` (no folder can be built
        from the name — an invalid name, which the gate refuses before any
        tool runs), `disabled` (no notes_root at all),
        `error` (the folder could not be READ — nothing was removed, nothing
        saved, the next pass retries). A note that cannot be read is listed
        in `errors`, never skipped silently, and is retried on the next pass.
        """
        folder = notes_folder(self._notes_root, ctx) if self._notes_root else None
        report: dict = {"ctx": ctx, "folder": folder, "state": "ok", "notes": 0,
                        "added": [], "updated": [], "removed": [],
                        "unchanged": 0, "errors": []}
        if not self._notes_root:
            report["state"] = "disabled"
            return report
        if folder is None:
            report["state"] = "outside"
            return report

        try:
            on_disk = _scan_notes(folder, self._notes_real.get(ctx))
        except OSError as exc:
            # An unconfirmed absence of a context whose notes are UNKNOWN
            # removes nothing either way: it is a context without notes.
            if not (isinstance(exc, _UnconfirmedAbsence)
                    and not self._notes_seen.get(ctx)
                    and not _own_note_points(ctx, m)):
                # A READ ERROR IS NEVER AN ABSENCE (TAC-243, TAC-255).
                # Measured: the FUSE answered EAGAIN under load (TAC-243),
                # then ENOENT during a `tachikoma-api` restart (TAC-255) —
                # each time the pass removed all the docs of GenAI. Nothing
                # is touched; the fingerprints stay those of the last good
                # pass, so the next one retries.
                report["state"] = "error"
                report["errors"].append({"doc_id": None,
                                         "error": f"{type(exc).__name__}: {exc}"})
                print(f"[gate] deepwiki of {ctx!r}: folder unreadable, nothing "
                      f"changed: {report['errors'][0]['error']}", flush=True)
                return report
            on_disk = {}
        else:
            try:   # strict: a component that does not answer keeps the old one
                self._notes_real[ctx] = os.path.realpath(folder, strict=True)
            except OSError:
                pass
        report["notes"] = len(on_disk)
        fingerprints = {doc: fp for doc, (_path, fp) in on_disk.items()}
        seen = self._notes_seen.get(ctx)
        if seen is not None and seen == fingerprints:
            report["unchanged"] = len(on_disk)
            report["state"] = "ok" if on_disk else "no_notes"
            return report

        if ctx not in self._inherited_purged:
            # Rule C3 (TAC-936): ancestor notes an older gate COPIED here.
            self._forget_inherited_copies(ctx, m)
            self._inherited_purged.add(ctx)
        own = _own_note_points(ctx, m)
        known_ids = {p.id for p in getattr(m, "points", [])}
        new_seen: dict[str, tuple[int, int]] = {}
        marks = self._note_marks.get(ctx, {})
        new_marks: dict[str, tuple[str, str]] = {}
        for doc_id, (path, fp) in on_disk.items():
            if seen is not None and seen.get(doc_id) == fp:
                new_seen[doc_id] = fp
                if doc_id in marks:
                    new_marks[doc_id] = marks[doc_id]
                report["unchanged"] += 1
                continue
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    body = fh.read()
            except OSError as exc:
                report["errors"].append({"doc_id": doc_id,
                                         "error": f"{type(exc).__name__}: {exc}"})
                continue
            olds = own.get(doc_id.lower(), [])
            pid = f"{doc_id}#{hashlib.sha256(body.encode('utf-8')).hexdigest()[:12]}"
            current = [p for p in olds if p.id == pid]
            had_doc = _wiki_doc_exists(m, doc_id)
            if current and (had_doc or m.journal is None):
                keep = current[0]
                report["unchanged"] += 1
            else:
                try:
                    keep = _ingest_note(m, ctx, doc_id, body, pid, known_ids)
                except Exception as exc:  # noqa: BLE001 — said in the report, retried next pass
                    report["errors"].append({"doc_id": doc_id,
                                             "error": f"{type(exc).__name__}: {exc}"})
                    continue
                report["updated" if (olds or had_doc) else "added"].append(doc_id)
            # Every OTHER point of this note is an older version or a duplicate
            # left by a once-per-process gate: out of retrieval.
            for p in olds:
                if p.id != keep.id:
                    m.forget_node(p.id, f"note {doc_id} superseded by {keep.id}",
                                  superseded_by=keep.id)
            new_seen[doc_id] = fp
            new_marks[doc_id] = (keep.id, _digest(body))

        # Deleted notes: what this gate ingested for ctx and the folder no
        # longer holds. Only OWN deepwiki traces are touched — never an
        # ancestor copy (C3's), never a doc another tool wrote.
        present = {d.lower() for d in on_disk}
        gone = {d for d in (seen or {}) if d.lower() not in present}
        for key, points in own.items():
            if key in present:
                continue
            for p in points:
                m.forget_node(p.id, f"note {key} removed from notes/")
            gone |= {d for d in _note_doc_ids(m) if d.lower() == key}
        for doc_id in sorted(gone):
            if m.journal is not None and _wiki_doc_exists(m, doc_id):
                m.journal.delete_wiki_doc(doc_id)
            report["removed"].append(doc_id)

        self._notes_seen[ctx] = new_seen
        self._note_marks[ctx] = new_marks
        changed = report["added"] or report["updated"] or report["removed"]
        if changed and getattr(m, "storage_path", None):
            m.save()
        if changed:
            print(f"[gate] deepwiki of {ctx!r}: +{len(report['added'])} "
                  f"~{len(report['updated'])} -{len(report['removed'])} "
                  f"({len(on_disk)} note(s) in {folder})", flush=True)
        if report["errors"]:
            print(f"[gate] deepwiki of {ctx!r}: {len(report['errors'])} "
                  f"note(s) not ingested: {report['errors']}", flush=True)
        report["state"] = "ok" if on_disk else "no_notes"
        return report

    @staticmethod
    def _forget_inherited_copies(ctx: str, m: Any) -> None:
        """Soft-forget the ancestor notes an older gate COPIED into `ctx`.

        Those content points carry `deepwiki` and the `ctx:<ancestor>` tag of
        their source. Left in place, a recall from the child would serve them
        as LOCAL memories — stale, and mislabeled. `forget_node` is reversible
        (state INVALID + ledger row), never a deletion; idempotent, since an
        invalidated point already carries `invalidated`.
        """
        # `add_tag` lowercases: `ctx:tachikoma.paralelle.GenAI` is stored as
        # `ctx:tachikoma.paralelle.genai` — compare in that form, or the
        # context's OWN notes would read as foreign and be forgotten.
        own = f"ctx:{ctx}".lower()
        stale = [p.id for p in getattr(m, "points", [])
                 if "deepwiki" in p.tags and "invalidated" not in p.tags
                 and any(t.startswith("ctx:") and t != own for t in p.tags)]
        for node_id in stale:
            m.forget_node(node_id, "TAC-936: ancestor note copied at ingestion; "
                                   "inheritance is served at query time")
        if stale:
            print(f"[gate] {ctx!r}: {len(stale)} inherited note copie(s) "
                  f"soft-forgotten (rule C3)", flush=True)

    # ── the context tag of a narrow account's writes ──────────────────
    def _mirrored_ingest(self, own: Any, account: str):
        """`ingest` for a narrow account: its memory, AND the context's.

        The point lands in the account's memory (what it will read back)
        and a copy lands in the context memory tagged `account:<account>`
        (what the manager reads). The tool adds its tags to the returned
        point afterwards: `_MirroredPoint` forwards them to both copies.
        """
        def ingest(content: str, *args: Any, **kwargs: Any) -> Any:
            p = own.ingest(content, *args, **kwargs)
            _tag_account(p, account)
            _log_tags(own, p)
            ctx_mem = self._context_memory()
            # The explicit id stays the account's: in the context memory it
            # could collide with another account's — the engine names it.
            q = ctx_mem.ingest(content, kind=kwargs.get("kind", "FACT"))
            _tag_account(q, account)
            q.tags.append(_mirror_tag(p.id))   # exact case: ids may carry capitals
            _log_tags(ctx_mem, q)
            return _MirroredPoint(p, q, ctx_mem)
        return ingest

    def _mirrored_forget(self, own: Any, account: str):
        """`forget_node` for a narrow account: its point AND its mirror (TAC-353).

        Measured on GenAI: a member's `forget` answered `forgotten` while the
        copy `_mirrored_ingest` left in the context memory stayed live — the
        manager kept recalling the fact. The mirror is found by its
        `mirror_of:<id>` tag, or, for a mirror written before that tag, by
        the account tag and the same content (one per forget). The answer
        names the mirrors forgotten: `[]` says none was found.
        """
        def forget_node(node_id: str, reason: str,
                        superseded_by: Optional[str] = None) -> dict:
            p = next((x for x in own.points if x.id == node_id), None)
            out = own.forget_node(node_id, reason, superseded_by=superseded_by)
            if not out.get("forgotten") or p is None:
                return out
            ctx_mem = self._context_memory()
            successor = None
            if superseded_by:
                q = _mirror_of(ctx_mem, superseded_by, None, account)
                successor = q.id if q is not None else None
            done = []
            q = _mirror_of(ctx_mem, node_id, p.content, account)
            if q is not None and ctx_mem.forget_node(
                    q.id, reason, superseded_by=successor).get("forgotten"):
                done.append(q.id)
            out["mirrors_forgotten"] = done
            return out
        return forget_node

    def _mirrored_save(self, own: Any):
        """`save` for a narrow account: both stores the write touched."""
        def save(*args: Any, **kwargs: Any) -> Any:
            out = own.save(*args, **kwargs)
            ctx_mem = self._context_memory()
            if ctx_mem.storage_path:
                ctx_mem.save()
            return out
        return save

    # ── a member's recall: its account + the context's notes (TAC-345) ──
    #
    # Decision A of TAC-344: a lobby member reads, on EVERY stage of its
    # recall chain (each stage is one call of tachikoma's `recall_inherited`,
    # served here under that stage's context), its own account PLUS the notes
    # of the stage's context — never another account's facts (the
    # `account:<x>` mirrors live in the same store), never the manager's.
    # The notes are the context's shared corpus, which the member may already
    # read (`authorize(token, ctx)`); they are asked in the store at call time,
    # never copied into the account (C3.3). `origin_ctx` is the stage's,
    # stamped by the caller as for any other hit.

    def _readable_notes(self) -> tuple[Any, dict[str, str]]:
        """(context memory, {point id: content}) of the notes a member reads.

        A point is a note only if `_refresh_notes` marked it — read from the
        folder, never from what a writer chose — AND its content is still the
        body read (same SHA-256). A `remember` tagged `deepwiki` /
        `note:notes:…`, a source `notes:…`, an explicit id `notes:x#…`: none
        of them is in the marks, so none passes.
        """
        from metacog.epistemic import EpistemicState

        ctx_mem = self._context_memory()        # the notes, refreshed once per request
        marks = {pid: digest for pid, digest
                 in self._note_marks.get(self._ctx_name(), {}).values()}
        notes: dict[str, str] = {}
        for p in getattr(ctx_mem, "points", []):
            if (p.id in marks and p.state not in (EpistemicState.INVALID,
                                                  EpistemicState.DEPRECATED)
                    and _digest(p.content) == marks[p.id]):
                notes[p.id] = p.content
        return ctx_mem, notes

    def _member_retrieve(self, own: Any):
        """`retrieve` for a narrow account: its memory, then the notes.

        Two pools, one answer: the account's own retrieve, and the context
        memory's restricted to the marked notes (`only_ids`). A hit of the
        second pool is kept only if its id AND content are a marked note's —
        a point that borrowed a note's id is dropped. Merged by score, cut to
        `k`. `cost` adds both pools: the notes are part of what the stage cost
        (E1's budget measures the stage as a whole).
        """
        def retrieve(query: str, **kwargs: Any) -> list:
            k = kwargs.get("k", 7)
            cost = kwargs.pop("cost", None)
            abstain = kwargs.pop("abstain", False)
            threshold = kwargs.pop("abstain_threshold", None)
            ctx_mem, notes = self._readable_notes()
            if abstain and own.abstains(query, threshold,
                                        points=self._member_cloud(own, ctx_mem, notes)):
                return []
            spent_own: dict = {}
            hits = list(own.retrieve(query, cost=spent_own, **kwargs))
            spent_notes: dict = {}
            if notes:
                found = ctx_mem.retrieve(query, cost=spent_notes,
                                         only_ids=list(notes), **kwargs)
                hits += [h for h in found if notes.get(h.get("id")) == h.get("content")]
                hits.sort(key=lambda h: h.get("score") or 0.0, reverse=True)
            if cost is not None:
                for key in set(spent_own) | set(spent_notes):
                    cost[key] = spent_own.get(key, 0) + spent_notes.get(key, 0)
            return hits[:k]
        return retrieve

    @staticmethod
    def _member_cloud(own: Any, ctx_mem: Any, notes: dict[str, str]) -> list:
        """The points a member's recall reads: its own, and the marked notes."""
        return [*own.points, *(p for p in ctx_mem.points
                               if notes.get(p.id) == p.content)]

    def _member_abstains(self, own: Any):
        """`abstains` for a narrow account, over what it reads: a note that
        stands out is an answer, not a gap — tachikoma reads a gap notice as
        an empty stage, and would drop the note with it."""
        def abstains(query: str, threshold: Optional[float] = None) -> bool:
            ctx_mem, notes = self._readable_notes()
            return own.abstains(query, threshold,
                                points=self._member_cloud(own, ctx_mem, notes))
        return abstains

    # ── delegation ────────────────────────────────────────────────────
    def __getattr__(self, name: str) -> Any:
        m = self._resolve()
        account = self._account_name(self._ctx_name())
        if account and name == "ingest":
            return self._mirrored_ingest(m, account)
        if account and name == "forget_node":
            return self._mirrored_forget(m, account)
        if account and name == "save":
            return self._mirrored_save(m)
        if account and name == "retrieve":
            return self._member_retrieve(m)
        if account and name == "abstains":
            return self._member_abstains(m)
        return getattr(m, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            super().__setattr__(name, value)
            return
        setattr(self._resolve(), name, value)


class _UnconfirmedAbsence(OSError):
    """The notes folder answered ENOENT / ENOTDIR and nothing confirms it."""


def _scan_notes(folder: str, real: Optional[str] = None,
                ) -> dict[str, tuple[str, tuple[int, int]]]:
    """{doc_id: (path, (mtime_ns, size))} for every `.md` under `folder`,
    recursively (measured: GenAI's `notes/trace/` held 14 notes a flat read
    missed). The doc id keeps the RELATIVE path — collision-proof. An absent
    folder is an empty dict: a context without notes.

    ONLY an absent folder is absent (TAC-243): `ENOENT` / `ENOTDIR`, or a
    path that is not a directory. Any other `OSError` — on the folder or on
    any sub-folder (`EAGAIN` of the FUSE, `EIO`, `ENOTCONN`) — RAISES: an
    unreadable folder read as empty would remove every note it holds.
    `os.path.isdir` and a bare `os.walk` both swallow those errors.

    And ENOENT itself is only an absence once CONFIRMED (TAC-255): the FUSE
    ResourceFS answers ENOENT for a folder that exists whenever its backend
    cannot resolve it (measured: `tachikoma-api` restarting, 17 docs of
    GenAI removed then re-added). `real` is the folder's real path at the
    last pass that read it — deployed, the local disk the FUSE link points
    at. The disk confirms: absent there too → absent; present there → the
    FUSE lied, RAISES. A folder that is its own real path (no link) is
    answered by the filesystem that holds it → absent. No `real` (nothing
    read since the start) → `_UnconfirmedAbsence`: the caller removes
    nothing if the context has known notes. A notes folder deleted while
    the gate was down is therefore confirmed by no pass — its docs stay
    until the folder is read again, e.g. recreated EMPTY."""
    out: dict[str, tuple[str, tuple[int, int]]] = {}
    try:
        st = os.stat(folder)
    except (FileNotFoundError, NotADirectoryError) as exc:
        if real is None:
            raise _UnconfirmedAbsence(
                exc.errno, f"{exc.strerror}, unconfirmed: its real path is "
                "unknown (not read since the start)", folder) from exc
        if real != folder:
            try:
                st = os.stat(real)
            except (FileNotFoundError, NotADirectoryError):
                return out          # the disk itself says absent
            if stat.S_ISDIR(st.st_mode):
                raise OSError(exc.errno, f"{exc.strerror} through the FUSE, "
                              f"yet present on disk at {real}", folder) from exc
        return out
    if not stat.S_ISDIR(st.st_mode):
        return out

    def _fail(exc: OSError) -> None:
        raise exc

    for root, _dirs, files in sorted(os.walk(folder, onerror=_fail)):
        for filename in sorted(files):
            if not filename.endswith(".md"):
                continue
            path = os.path.join(root, filename)
            rel = os.path.relpath(path, folder)[:-3].replace(os.sep, "/")
            try:
                st = os.stat(path)
                fp = (st.st_mtime_ns, st.st_size)
            except OSError:
                # Listed but not stat-able: kept, so the read fails LOUDLY
                # in the report instead of the note vanishing from the wiki.
                fp = (-1, -1)
            out[f"notes:{rel}"] = (path, fp)
    return out


def _own_note_points(ctx: str, m: Any) -> dict[str, list[Any]]:
    """The context's OWN live deepwiki content points, keyed by lowercased
    doc id. Own = tagged `ctx:<ctx>` (an ancestor copy carries its source's).
    `add_tag` lowercases, hence the key; the content-addressed id
    `<doc_id>#<hash>` keeps the case."""
    from metacog.epistemic import EpistemicState

    own_tag = f"ctx:{ctx}".lower()
    out: dict[str, list[Any]] = {}
    for p in getattr(m, "points", []):
        tags = p.tags or []
        if "deepwiki" not in tags or own_tag not in tags:
            continue
        if p.state in (EpistemicState.INVALID, EpistemicState.DEPRECATED):
            continue
        if "#" in p.id and p.id.startswith("notes:"):
            key = p.id.rsplit("#", 1)[0].lower()
        else:   # a point written before TAC-938: auto id, the doc in its tag
            key = next((t[len("note:"):] for t in tags
                        if t.startswith("note:notes:")), "")
        if key:
            out.setdefault(key, []).append(p)
    return out


def _digest(text: str) -> str:
    """The note mark's hash: SHA-256 of the text, as the gate read it."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _wiki_doc_exists(m: Any, doc_id: str) -> bool:
    return m.journal is not None and m.journal.get_wiki_doc(doc_id) is not None


def _note_doc_ids(m: Any) -> list[str]:
    """The `notes:*` doc ids of the memory's journal ([] without one)."""
    if m.journal is None:
        return []
    return [d for d in m.journal.all_wiki_doc_ids() if d.startswith("notes:")]


def _ingest_note(m: Any, ctx: str, doc_id: str, body: str, pid: str,
                 known_ids: set) -> Any:
    """The two ingestions of one note — the DOC, then the CONTENT point."""
    m.import_okf(doc_id, body)
    # A body that comes BACK (A → B → A) finds its old id taken by the
    # forgotten point: a suffix, never a reuse of a forgotten node.
    free, n = pid, 1
    while free in known_ids:
        n += 1
        free = f"{pid}.{n}"
    # The engine's ingest() takes NO tags (measured: TypeError) — the MCP tool
    # adds them to the point AFTER creation (add_tag + journal tag index).
    p = m.ingest(body, kind="FACT", id=free)
    known_ids.add(p.id)
    p.add_tag(f"note:{doc_id}", f"ctx:{ctx}", "deepwiki")
    _log_tags(m, p)
    return p


def _tag_account(p: Any, account: str) -> None:
    """Tag `p` with `account:<account>` in the EXACT case of the id (TAC-274).

    `Point.add_tag` lowercases: the tag read `account:tachikoma-genai-archiviste`
    while the folder kept `accounts/tachikoma-GenAI-archiviste`. The tag is
    the folder's name; reads match tags case-insensitively (`match_tag`).
    """
    tag = f"account:{account}"
    if tag not in p.tags:
        p.tags.append(tag)


def _mirror_tag(own_id: str) -> str:
    """The tag naming the account point a context-memory mirror copies."""
    return f"mirror_of:{own_id}"


def _mirror_of(ctx_mem: Any, own_id: str, content: Optional[str],
               account: str) -> Any:
    """The live mirror of the account point `own_id` in the context memory.

    By its `mirror_of:` tag; failing that, when `content` is given, a mirror
    written before the tag (TAC-213 → TAC-353): the same account (any case,
    `match_tag`'s rule), the same content, and no `mirror_of:` of its own.
    """
    tag, acct = _mirror_tag(own_id), f"account:{account}".lower()
    live = [q for q in getattr(ctx_mem, "points", [])
            if "invalidated" not in q.tags]
    for q in live:
        if tag in q.tags:
            return q
    if content is None:
        return None
    for q in live:
        if (q.content == content
                and any(t.lower() == acct for t in q.tags)
                and not any(t.startswith("mirror_of:") for t in q.tags)):
            return q
    return None


def _log_tags(m: Any, p: Any) -> None:
    """Index a point's tags in its memory's journal (no-op without one)."""
    try:
        if m.journal is not None:
            m.journal.log_tags(p.id, p.tags)
    except Exception:  # noqa: BLE001 — the tag index is an index, not the store
        pass


class _MirroredPoint:
    """The account's point, whose tags also reach its context-memory copy."""

    def __init__(self, own: Any, mirror: Any, mirror_memory: Any):
        self._own = own
        self._mirror = mirror
        self._mirror_memory = mirror_memory

    def add_tag(self, *tags: str) -> "_MirroredPoint":
        self._own.add_tag(*tags)
        self._mirror.add_tag(*tags)
        _log_tags(self._mirror_memory, self._mirror)
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._own, name)


#: The MCP session header (streamable HTTP transport).
SESSION_HEADER = "mcp-session-id"


class _Binding(NamedTuple):
    """What a session was opened under, and the yes the ACL gave it."""

    pair: tuple[str, str]   # (context, account)
    digest: bytes           # SHA-256 of the `initialize`'s bearer
    auth_ctx: str           # the context the ACL said yes ON (TAC-272: the asked one)
    user: str               # the user the ACL returned for it


class _SessionBindings:
    """session id → the (context, account) it was opened under, and its yes.

    Bounded like the SDK's own session table (`max_sessions`, 10 000 by
    default): past the bound the OLDEST binding is dropped, and a call on
    that session gets a 404 from the gate — the client re-initializes, as
    MCP prescribes for an unknown session. Fail-closed: a session the gate
    does not know is never served.
    """

    BOUND = 10_000

    def __init__(self) -> None:
        from collections import OrderedDict
        self._map: "OrderedDict[str, _Binding]" = OrderedDict()
        self._lock = threading.Lock()

    def bind(self, session: str, binding: _Binding) -> None:
        with self._lock:
            self._map[session] = binding
            while len(self._map) > self.BOUND:
                self._map.popitem(last=False)

    def get(self, session: str) -> Optional[_Binding]:
        with self._lock:
            return self._map.get(session)

    def drop(self, session: str) -> None:
        with self._lock:
            self._map.pop(session, None)


def context_gate(authorize_fn: Any = None, warm: Any = None) -> Any:
    """The middleware class: context header, then the ACL, once per session.

    `authorize_fn(token, ctx) -> user` defaults to `authorize` (resolved at call
    time); tests inject a fake. The check is blocking urllib — run in a thread
    so a cold 17 s ACL never freezes the other contexts' requests.

    `warm()` (the gate's `models`) runs in a thread too, AFTER the ACL said
    yes: the first authorized request loads the ONNX models there — 4-10 s
    measured on the event loop before (TAC-237), omni deaf to everyone. Once
    loaded it returns at once. Only an authorized caller can trigger the load.

    `authorize_fn` runs ONCE per MCP session (TAC-299): a request of a bound
    session whose bearer, context and account are those of its `initialize`
    reuses that yes; anything else is checked again from scratch.
    """
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse

    sessions = _SessionBindings()

    class _ContextGate(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            ctx = (request.headers.get(CTX_HEADER) or "").strip()
            if not ctx:
                return JSONResponse(
                    {"detail": "en HTTP le contexte est obligatoire : "
                               f"l'en-tête {CTX_HEADER} est absent"}, status_code=400)
            # NAMES BEFORE ANYTHING (TAC-213): no path, no ACL call is built
            # from a name that is not a context / account name.
            if not valid_context_name(ctx):
                return JSONResponse(
                    {"detail": f"nom de contexte invalide dans {CTX_HEADER} : "
                               f"{ctx!r} (segments [A-Za-z0-9_-] séparés par "
                               "des points)"}, status_code=400)
            account = (request.headers.get(ACCOUNT_HEADER) or "").strip()
            if account and not valid_account_name(account):
                return JSONResponse(
                    {"detail": f"nom de compte invalide dans {ACCOUNT_HEADER} : "
                               f"{account!r}"}, status_code=400)
            # AN ANCESTOR STAGE OF A RECALL (TAC-272): authorized on the
            # context the recall was asked for, READ-ONLY, and only on its
            # chain. Checked before the ACL: a structural refusal costs no call.
            auth_ctx = ctx
            body: Optional[bytes] = None
            recall_for = (request.headers.get(RECALL_FOR_HEADER) or "").strip()
            if recall_for:
                if not valid_context_name(recall_for):
                    return JSONResponse(
                        {"detail": f"nom de contexte invalide dans "
                                   f"{RECALL_FOR_HEADER} : {recall_for!r}"},
                        status_code=400)
                if not is_strict_ancestor(ctx, recall_for):
                    return JSONResponse(
                        {"detail": f"{ctx!r} n'est pas un ancêtre de "
                                   f"{recall_for!r} : {RECALL_FOR_HEADER} ne "
                                   "sert que la chaîne d'héritage"}, status_code=403)
                if request.method != "POST":
                    refused = "la méthode HTTP " + request.method
                else:
                    body = await request.body()
                    refused = recall_for_refusal(body)
                if refused:
                    return JSONResponse(
                        {"detail": f"sous {RECALL_FOR_HEADER} la mémoire de "
                                   f"{ctx!r} est en lecture seule : {refused} "
                                   "est refusé"}, status_code=403)
                auth_ctx = recall_for
            import anyio
            # The context's own account is "" whether the header is absent
            # or names the context — the proxy reads both as the same memory.
            pair = (ctx, "" if account == ctx else account)
            session = (request.headers.get(SESSION_HEADER) or "").strip()
            bound = sessions.get(session) if session else None
            token = _bearer(request.headers)
            digest = _token_digest(token)
            # ONE AUTHORIZATION PER SESSION (TAC-299): the yes of the
            # `initialize` serves the rest of ITS session, and only when
            # bearer, context, account and the context the yes was given on
            # (`auth_ctx`, TAC-272) are all the same. Anything else —
            # another bearer, another context, another account, an unbound
            # session — goes through the full check below.
            if (bound is not None and bound.pair == pair
                    and bound.auth_ctx == auth_ctx
                    and hmac.compare_digest(bound.digest, digest)):
                user = bound.user
            else:
                try:
                    user = await anyio.to_thread.run_sync(
                        authorize_fn or authorize, token, auth_ctx)
                except Denied as e:
                    return JSONResponse({"detail": str(e)}, status_code=e.status)
            # A LOBBY MEMBER IS ITS TOKEN'S ACCOUNT (TAC-274): with or
            # without the header, it is served its own memory, never the
            # context's. Measured before (TAC-262): a member token without
            # the header read the manager's facts. A header naming anything
            # else — the context, its manager, another member — is a 403.
            if LOBBY_SCOPE in token_scopes(token):
                if account and account != user:
                    return JSONResponse(
                        {"detail": f"{user!r} est membre de salon : il opère sous "
                                   f"son propre compte, jamais sous {account!r}"},
                        status_code=403)
                if not valid_account_name(user) or user == ctx:
                    # Its id names its folder: fail-closed, never a path
                    # built from it, never the context memory by accident.
                    return JSONResponse(
                        {"detail": f"membre de salon au compte inutilisable : "
                                   f"{user!r}"}, status_code=403)
                account = user
            # THE ACCOUNT IS VERIFIED, never trusted: a caller narrows to ITS
            # OWN account (the user the ACL just authenticated), or stays on
            # the context's. Naming another account would read its memory.
            elif account and account != ctx and account != user:
                return JSONResponse(
                    {"detail": f"{user!r} ne peut pas opérer sous le compte "
                               f"{account!r} : seul son propre compte (ou celui "
                               "du contexte) est permis"}, status_code=403)
            # A SESSION SERVES THE CONTEXT IT WAS OPENED UNDER (TAC-934). The
            # MCP session's server task is started by the `initialize`
            # request and copies ITS contextvars: every later call of that
            # session runs under the context of the initialize, whatever
            # header it carries. Measured: a session opened under `iso-alpha`,
            # called with `x-tachikoma-context: iso-beta` (authorized for
            # beta), was served alpha's fact. So a session is bound to its
            # (context, account) and a request that names another pair is
            # refused — never served a memory its header did not ask for.
            if session:
                if bound is None:
                    return JSONResponse(
                        {"detail": f"session MCP inconnue du gate : {session!r} "
                                   "— rouvrir une session (initialize)"},
                        status_code=404)
                if bound.pair != pair:
                    return JSONResponse(
                        {"detail": f"la session {session!r} a été ouverte sous le "
                                   f"contexte {bound.pair[0]!r} "
                                   f"(compte {bound.pair[1]!r}) : "
                                   f"elle ne sert pas {ctx!r} (compte {pair[1]!r}) "
                                   "— une session par contexte"}, status_code=409)
            if warm is not None and request.method == "POST":
                if body is None:
                    body = await request.body()
                if needs_warm(request.method, body):
                    await anyio.to_thread.run_sync(warm)
            _current_ctx.set(ctx)
            _current_account.set(account)
            # A NARROW ACCOUNT'S STORE IS WRITTEN UNDER ITS OWN TOKEN (OO·V2·M3,
            # TAC2-1157): on `Neo4jBackend` the records are owned by their
            # writer, and the account's store is the account's — the bearer that
            # the checks above just bound to it. The context's store keeps the
            # gate's own token (`OMNI_STORE_TOKEN`); the pickle ignores both.
            from metacog.store.neo4j_backend import store_token
            store_token.set(token if account and account != ctx else "")
            # A new request: the notes are re-read once (TAC-938).
            global _requests_seen
            _requests_seen += 1
            response = await call_next(request)
            opened = (response.headers.get(SESSION_HEADER) or "").strip()
            if opened and not session:
                # Reached only past a yes of the ACL: a refusal is never kept.
                sessions.bind(opened, _Binding(pair, digest, auth_ctx, user))
            elif (session and request.method == "DELETE"
                  and response.status_code < 300):
                # The session is closed: its yes dies with it.
                sessions.drop(session)
            return response

    return _ContextGate




def build_gated_app(storage_root: str, notes_root: str,
                    surface: Optional[str] = None,
                    authorize_fn: Any = None) -> Any:
    """The omni MCP app, GATED per context — ready to serve over HTTP.

    This is the tachikoma deployment entry point: the FastMCP app of
    `build_app` (no tool changed), wrapped in a middleware that sets the
    context after the ACL said yes. `storage_root` isolates memories
    (`<root>/<ctx>/memory.pkl`); `notes_root` is the root of tachikoma context
    folders (`<root>/<ctx>/notes` is the context's wiki).
    """
    from metacog.mcp_server import build_app

    proxy = ContextualMemory(storage_root, notes_root)
    mcp_app = build_app(memory=proxy, surface=surface)

    # The streamable HTTP app of FastMCP, under OUR middleware: every request
    # carries its context before any tool runs.
    inner = mcp_app.streamable_http_app()

    # THE LIFESPAN CARRIES OVER, it is vital: the streamable session manager
    # of FastMCP initializes its task group INSIDE its app's lifespan. Our
    # wrapper must carry THE SAME lifespan — borrow it from inner, never
    # rewrite it. Without it: "Task group is not initialized", every request
    # 500, server alive but deaf.
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.routing import Mount

    return Starlette(
        # THE SAME LIFESPAN as the MCP app (the session manager lives there).
        lifespan=inner.router.lifespan_context,
        middleware=[Middleware(context_gate(authorize_fn, warm=proxy.models))],
        routes=[Mount("/", app=inner)]), mcp_app, inner


#: The store backends the SERVED gate may run on (TAC2-1232, OO3-7). The pickle
#: (`PickleBackend`, the `METACOG_STORE` default) is kept for the tests and the
#: local plugin (`bin/metacog-mcp.sh`, `~/.metacog`) and is never served —
#: decision D9 of DESIGN_OMNI_ONTOLOGIE, a PROVISIONAL working hypothesis (not
#: yet decided by Chrys, TAC2-1185): widening this set is the revert.
SERVED_STORES = frozenset({"neo4j", "falkordb", "graph"})


#: Where the served gate keeps its usage journal (JC2-6, TAC2-1212 ; card J5 of
#: Paperclip TAC-2455). Unset or `sqlite` : the `<store>.journal.db` file, as
#: before. `proxy` : written by the context's infra-proxy, read once by the API,
#: then in memory (`metacog.journal_proxy`) — for the stores listed in
#: `OMNI_JOURNAL_CONTEXTS` (comma separated store keys : `ctx` or
#: `ctx/accounts/acc` ; unset = every store ; a listed `ctx` covers its narrow
#: accounts, whose rows go to the same `infra-proxy:<ctx>`). A store left out keeps
#: the SQLite journal : a context without a deployed `infra-proxy:<ctx>` has nowhere
#: to write. Where the mutable state (tags, wiki, OKF) lives is `OMNI_STATE`'s.
JOURNAL_ENV = "OMNI_JOURNAL"
JOURNAL_CONTEXTS_ENV = "OMNI_JOURNAL_CONTEXTS"
JOURNAL_MODES = frozenset({"", "sqlite", "proxy"})


def require_journal_mode() -> str:
    """The journal mode the gate will serve — or a refusal BEFORE it listens."""
    mode = os.environ.get(JOURNAL_ENV, "").strip()
    if mode not in JOURNAL_MODES:
        raise SystemExit(f"[gate] refused to start: {JOURNAL_ENV}={mode!r} is not one "
                         f"of {sorted(JOURNAL_MODES - {''})} (unset = sqlite)")
    return mode or "sqlite"


#: Where the gate keeps the journal's mutable STATE (D10 — Paperclip TAC-2465).
#: Unset or `sqlite` : in `<store>.journal.db`, as before. `neo4j` : `memory_wiki_doc`
#: records and the store's `okf_vocab` / `ref_remaps`, through the API
#: (`metacog.journal_state_neo4j`), for the stores listed in `OMNI_STATE_CONTEXTS`
#: (same form as `OMNI_JOURNAL_CONTEXTS` ; unset = every store). The tag index is
#: rebuilt from the points at open. Removing the variable is the revert : the
#: `.journal.db` files are never written by the `neo4j` mode, so they still hold
#: the state as it was before the switch.
STATE_ENV = "OMNI_STATE"
STATE_CONTEXTS_ENV = "OMNI_STATE_CONTEXTS"
GRAPH_STATE_MODES = frozenset({"neo4j", "falkordb", "graph"})
STATE_MODES = frozenset({"", "sqlite"}) | GRAPH_STATE_MODES


def require_state_mode() -> str:
    """The state mode the gate will serve — or a refusal BEFORE it listens."""
    mode = os.environ.get(STATE_ENV, "").strip()
    if mode not in STATE_MODES:
        raise SystemExit(f"[gate] refused to start: {STATE_ENV}={mode!r} is not one "
                         f"of {sorted(STATE_MODES - {''})} (unset = sqlite)")
    return mode or "sqlite"


def _listed(env: str, key: str) -> bool:
    """Is the store `key` in the list of `env` (unset = every store)?

    A listed context covers its narrow accounts (`ctx/accounts/acc`) : their journal
    goes to the context's own proxy (`open_proxy_journal(ctx, account)`), and their
    state to the context's records. An exact match only (until TAC-2492) left every
    account store of a listed context on its `.journal.db` — the `lsof` proof held
    only while no account was recalled."""
    listed = {k.strip() for k in os.environ.get(env, "").split(",") if k.strip()}
    return not listed or key in listed or key.partition("/accounts/")[0] in listed


def state_journal_for(key: str) -> Any:
    """The Neo4j state of the store `key`, or None when it stays in the file.

    NOT failure-safe, unlike the usage journal : a state that cannot be loaded is
    refused (`CorruptStoreError`), because serving an empty wiki would re-ingest
    the notes over the real one."""
    mode = require_state_mode()
    if mode not in GRAPH_STATE_MODES or not _listed(STATE_CONTEXTS_ENV, key):
        return None
    from metacog.journal_state_neo4j import Neo4jStateJournal
    from metacog.store import open_graph_backend

    ctx, _, account = key.partition("/accounts/")
    return Neo4jStateJournal(open_graph_backend(context_path=ctx, account=account, kind=mode))


def journal_for(key: str, path: str) -> Any:
    """The journal of the store `key` : its usage journal (`usage_journal_for`) with
    its state where `OMNI_STATE` puts it. None = `Memory` opens the file itself."""
    state = state_journal_for(key)
    usage = usage_journal_for(key, path, state=state)
    if state is None or usage is not None:
        return usage
    from metacog.journal import Journal
    from metacog.journal_state_neo4j import SplitJournal

    return SplitJournal(Journal(f"{path}.journal.db"), state)


def usage_journal_for(key: str, path: str, state: Any = None) -> Any:
    """The usage journal of the store `key`, or None for the `journal_path` file.

    Failure-safe like every journal of omni : a proxy journal that cannot be
    built (no `ray`, no bearer) logs and falls back to the SQLite file."""
    if require_journal_mode() != "proxy":
        return None
    if not _listed(JOURNAL_CONTEXTS_ENV, key):
        return None
    try:
        from metacog.journal_proxy import open_proxy_journal

        ctx, _, account = key.partition("/accounts/")
        return open_proxy_journal(ctx, account, state_path=f"{path}.journal.db",
                                  state=state)
    except Exception:
        import logging
        logging.getLogger(__name__).warning(
            "[gate] proxy journal unavailable for %s — SQLite journal kept", key,
            exc_info=True)
        return None


def require_served_store() -> str:
    """The store backend the gate will serve — or a refusal BEFORE it listens.

    Read with the same rule as `Memory` (`metacog.store.backend_name`), so an
    unset `METACOG_STORE` is the pickle default and is refused like an explicit
    `pickle`. Raised at startup, not on the first request: a gate serving a
    pickle next to a Neo4j that holds the context would be two memories of one
    context, and the first request would not say so.
    """
    from metacog.store import ENV, backend_name

    name = backend_name()
    if name not in SERVED_STORES:
        given = os.environ.get(ENV)
        raise SystemExit(
            f"[gate] refused to start: {ENV}={given!r} selects the {name!r} store"
            + (" (unset = the pickle default)" if not given else "")
            + f"; the served gate runs on {', '.join(sorted(SERVED_STORES))} only "
            "(TAC2-1232, D9: the pickle is for tests and the local plugin). "
            f"Set {ENV}=neo4j and OMNI_STORE_TOKEN or OMNI_STORE_TOKEN_FILE.")
    return name


def main() -> None:
    """The gated server launcher — the same variables processes.toml sets.

    OMNI_HTTP_PORT (default 8788), OMNI_STORAGE_ROOT, OMNI_NOTES_ROOT,
    METACOG_SURFACE (optional), METACOG_STORE (`neo4j` — anything else is
    refused before the gate listens, `require_served_store`).
    """
    store = require_served_store()
    journal_mode = require_journal_mode()
    state_mode = require_state_mode()
    import uvicorn

    port = int(os.environ.get("OMNI_HTTP_PORT", "8788"))
    storage_root = os.environ.get(
        "OMNI_STORAGE_ROOT", os.path.expanduser("~/.omni/contexts"))
    notes_root = os.environ.get("OMNI_NOTES_ROOT", "")
    surface = os.environ.get("METACOG_SURFACE") or None

    outer, mcp_app, inner = build_gated_app(storage_root, notes_root, surface)
    print(f"[gate] omni gated per context on :{port} — store {store} "
          f"(layout {storage_root}), notes {notes_root or '(disabled)'}, "
          f"usage journal {journal_mode}"
          + (f" for {os.environ.get(JOURNAL_CONTEXTS_ENV) or 'every store'}"
             if journal_mode == "proxy" else "")
          + f", state {state_mode}"
          + (f" for {os.environ.get(STATE_CONTEXTS_ENV) or 'every store'}"
             if state_mode == "neo4j" else ""), flush=True)
    # WE SERVE `outer` — the wrapper WITH the context middleware. Serving
    # `inner` (the bare MCP app) would serve without the gate: measured,
    # initialize without header returned 200. The lifespan is inner's,
    # carried by outer (see build_gated_app).
    uvicorn.run(outer, host=os.environ.get("OMNI_HTTP_HOST", "127.0.0.1"),
                port=port)


if __name__ == "__main__":
    main()
