"""Tests for the local/stdio MCP server (``mcp_server/server.py``).

Deterministic and offline: the HTTP layer is stubbed with ``httpx.MockTransport``
so no API, database, network, or LLM is touched. These lock the two things
that make the MCP a faithful mirror of the read API:

1. every tool hits the correct /api/* path and forwards its params, and
2. the API JSON is passed through verbatim (so the tool output cannot drift
   from the frozen API contract), with HTTP errors surfaced as usable messages.

Run:
    python -m pytest tests/ -q
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from propaths_mcp import server as srv


def _run(coro):
    return asyncio.run(coro)


def _install_mock(monkeypatch, handler):
    """Point the server's client factory at a MockTransport driven by `handler`."""
    monkeypatch.setattr(
        srv, "_make_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _recording_handler(recorded: list, payload, status: int = 200):
    """A handler that records each request and returns a fixed JSON `payload`."""
    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(request)
        return httpx.Response(status, json=payload)
    return handler


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def test_all_tools_registered_and_annotated():
    tools = _run(srv.server.list_tools())
    names = {t.name for t in tools}
    assert names == {
        "search_proteins", "get_protein", "get_interaction",
        "get_pathway_tree", "get_interaction_between",
        "list_interactions", "list_interaction_types", "get_pathway",
        "get_highlights", "export_network", "describe_schema",
    }
    # every tool advertises read-only + idempotent + closed-world
    for t in tools:
        assert t.annotations is not None
        assert t.annotations.read_only_hint is True
        assert t.annotations.idempotent_hint is True
        assert t.annotations.open_world_hint is False


def test_resources_prompts_and_templates_registered():
    resources = {str(r.uri) for r in _run(srv.server.list_resources())}
    assert resources == {
        "propaths://schema",
        "propaths://interaction-types", "propaths://pathways/tree",
    }
    templates = {t.uri_template for t in _run(srv.server.list_resource_templates())}
    assert templates == {"propaths://protein/{symbol}"}
    prompts = {p.name for p in _run(srv.server.list_prompts())}
    assert prompts == {"profile-protein", "strongest-evidence", "explain-pathway"}


def test_get_protein_tool_schema_exposes_symbol():
    tools = {t.name: t for t in _run(srv.server.list_tools())}
    props = tools["get_protein"].input_schema.get("properties", {})
    assert "symbol" in props


# ---------------------------------------------------------------------------
# Path routing + pass-through
# ---------------------------------------------------------------------------

def test_get_protein_hits_path_and_returns_overview(monkeypatch):
    rec: list = []
    body = {"main": "ATXN3", "protein": {"symbol": "ATXN3"},
            "proteins": ["ATXN3", "VCP"],
            "interactions": [], "chains": [], "pathways": []}
    _install_mock(monkeypatch, _recording_handler(rec, body))

    result = _run(srv.get_protein("ATXN3"))

    assert rec[0].url.path == "/api/protein/ATXN3"
    # get_protein returns the compact overview, not the raw page
    assert result["main"] == "ATXN3"
    assert result["counts"] == {"interactions": 0, "pathways": 0, "proteins": 2}
    assert "note" in result


def test_get_interaction_is_verbatim_passthrough(monkeypatch):
    # detail tools stay pure pass-through (only get_protein is projected)
    rec: list = []
    body = {"id": "i1", "source": "ATXN3", "target": "VCP",
            "functions": [{"function": "x"}], "mechanism": "deep prose"}
    _install_mock(monkeypatch, _recording_handler(rec, body))
    assert _run(srv.get_interaction("i1")) == body


def test_search_forwards_query_and_limit(monkeypatch):
    rec: list = []
    _install_mock(monkeypatch, _recording_handler(rec, {"query": "AT", "results": []}))

    _run(srv.search_proteins("AT", limit=5))

    assert rec[0].url.path == "/api/search"
    assert dict(rec[0].url.params) == {"q": "AT", "limit": "5"}


def test_interaction_orient_query_is_optional(monkeypatch):
    rec: list = []
    _install_mock(monkeypatch, _recording_handler(rec, {"id": "i1"}))

    _run(srv.get_interaction("i1", query="ATXN3"))
    assert rec[0].url.path == "/api/interaction/i1"
    assert dict(rec[0].url.params) == {"query": "ATXN3"}

    _run(srv.get_interaction("i1"))
    assert dict(rec[1].url.params) == {}        # no query param when omitted


def test_pathway_tree_path(monkeypatch):
    rec: list = []
    _install_mock(monkeypatch, _recording_handler(rec, {"pathways": [], "count": 0}))
    _run(srv.get_pathway_tree())
    assert rec[0].url.path == "/api/pathways/tree"


def test_path_segment_is_url_encoded(monkeypatch):
    rec: list = []
    _install_mock(monkeypatch, _recording_handler(rec, {}))
    _run(srv.get_protein("A/B"))
    # a stray slash must stay percent-encoded on the wire so it cannot escape
    # the path segment (`.path` decodes it back; the raw URL preserves it)
    assert "/api/protein/A%2FB" in str(rec[0].url)


def test_respects_PROPATHS_API_URL_env(monkeypatch):
    rec: list = []
    monkeypatch.setenv("PROPATHS_API_URL", "http://example.test:9000/")
    _install_mock(monkeypatch, _recording_handler(rec, {"pathways": []}))
    _run(srv.get_pathway_tree())
    assert str(rec[0].url) == "http://example.test:9000/api/pathways/tree"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_http_404_becomes_structured_error(monkeypatch):
    rec: list = []
    _install_mock(
        monkeypatch,
        _recording_handler(rec, {"detail": "Protein not found: ZZZ"}, status=404),
    )
    result = _run(srv.get_protein("ZZZ"))
    assert result == {"error": "Protein not found: ZZZ", "status": 404}


def test_unreachable_api_returns_error_with_hint(monkeypatch):
    # A raised exception would be swallowed by MCP into a generic "Error
    # executing tool" message, so the tool RETURNS a structured error instead.
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    _install_mock(monkeypatch, boom)
    result = _run(srv.get_pathway_tree())
    assert result["status"] is None
    assert "Could not reach the ProPaths API" in result["error"]
    assert "PROPATHS_API_URL" in result["error"]


# ---------------------------------------------------------------------------
# _summarize_protein_page — the agent-sized projection (pure)
# ---------------------------------------------------------------------------

def _full_page() -> dict:
    return {
        "main": "ATXN3",
        "protein": {"symbol": "ATXN3", "hgncId": "HGNC:7106"},
        "proteins": ["ATXN3", "VCP", "TP53"],
        "pathways": [
            {"id": "root1", "name": "Proteostasis", "hierarchyLevel": 0, "parentId": None},
            {"id": "p2", "name": "ERAD", "hierarchyLevel": 2, "parentId": "root1"},
        ],
        "interactions": [{
            "id": "i1", "source": "ATXN3", "target": "VCP", "kind": "binds",
            "direction": "bidirectional", "type": "direct", "functionCount": 2,
            "evidenceCount": 3, "supportSummary": "ATXN3 binds VCP",
            "summary": "long...", "mechanism": "M" * 500, "effect": "e",
            "functions": [{"function": "f1", "canonicalPathwayId": "p2",
                           "effectDescription": "X" * 500}],
            "evidence": [{"pmid": "1", "keyFinding": "K" * 500}], "pmids": ["1", "2"],
        }],
        "chains": [{
            "id": "c1", "nodes": ["ATXN3", "VCP", "TP53"], "length": 2,
            "netArrow": "activates", "netDirection": "query_to_terminal",
            "terminalNode": "TP53", "terminalEffect": "te", "supportSummary": "chain s",
            "cascadeNarrative": "N" * 500, "hops": [{"mechanism": "M" * 500}],
        }],
    }


def test_summarize_drops_heavy_prose_keeps_headlines_and_resolves_pathways():
    s = srv._summarize_protein_page(_full_page())
    assert s["counts"] == {"interactions": 1, "pathways": 2, "proteins": 3}
    assert s["pathwayRoots"] == ["Proteostasis"]

    ix = s["interactions"][0]
    assert ix["id"] == "i1" and ix["kind"] == "binds"
    assert ix["supportSummary"] == "ATXN3 binds VCP"
    assert ix["pathways"] == ["ERAD"]                 # id resolved to name
    for heavy in ("functions", "evidence", "mechanism", "summary", "effect"):
        assert heavy not in ix

    # chains are SHELVED: the overview must not surface them even if present in the page
    assert "chains" not in s and "chains" not in s["counts"]


def test_summarize_is_smaller_than_raw_page():
    page = _full_page()
    assert len(json.dumps(srv._summarize_protein_page(page))) < len(json.dumps(page))


def test_summarize_handles_edge_with_no_functions():
    page = _full_page()
    page["interactions"][0]["functions"] = []
    s = srv._summarize_protein_page(page)
    assert s["interactions"][0]["pathways"] == []


# ---------------------------------------------------------------------------
# New tools: path routing + pass-through
# ---------------------------------------------------------------------------

def test_types_and_highlights_paths(monkeypatch):
    rec: list = []
    _install_mock(monkeypatch, _recording_handler(rec, {"ok": True}))
    _run(srv.list_interaction_types())
    _run(srv.get_highlights())
    assert [r.url.path for r in rec] == ["/api/interaction-types", "/api/highlights"]


def test_interaction_between_path(monkeypatch):
    rec: list = []
    _install_mock(monkeypatch, _recording_handler(rec, {"source": "ATXN3", "target": "VCP"}))
    out = _run(srv.get_interaction_between("ATXN3", "VCP"))
    assert rec[0].url.path == "/api/edge/ATXN3/VCP"
    assert out == {"source": "ATXN3", "target": "VCP"}          # pass-through


def test_list_interactions_forwards_filters(monkeypatch):
    rec: list = []
    _install_mock(monkeypatch, _recording_handler(rec, {"interactions": []}))
    _run(srv.list_interactions("ATXN3", kind="inhibits", min_evidence=3, sort="evidence", limit=10))
    assert rec[0].url.path == "/api/protein/ATXN3/interactions"
    assert dict(rec[0].url.params) == {
        "min_evidence": "3", "sort": "evidence", "order": "desc",
        "limit": "10", "kind": "inhibits"}


def test_get_pathway_path(monkeypatch):
    rec: list = []
    _install_mock(monkeypatch, _recording_handler(rec, {"pathway": {}}))
    _run(srv.get_pathway("abc-123"))
    assert rec[0].url.path == "/api/pathway/abc-123"


def test_export_network_returns_text(monkeypatch):
    rec: list = []
    def handler(request):
        rec.append(request)
        return httpx.Response(200, text="source\ttarget\nATXN3\tVCP\n")
    _install_mock(monkeypatch, handler)
    out = _run(srv.export_network("ATXN3", "tsv"))
    assert rec[0].url.path == "/api/protein/ATXN3/network"
    assert dict(rec[0].url.params) == {"format": "tsv"}
    assert out.startswith("source\ttarget")                    # raw text, not JSON


# ---------------------------------------------------------------------------
# Static schema (no HTTP) + resources + completion
# ---------------------------------------------------------------------------

def test_describe_schema_is_static_and_offline():
    guide = _run(srv.describe_schema())
    assert {"edgeKinds", "interactionTypes", "directions", "flow"} <= set(guide)
    assert guide["edgeKinds"]["activates"]
    # schema resource returns the same static guide
    assert _run(srv.schema_resource()) == guide


def test_completion_suggests_symbols(monkeypatch):
    from types import SimpleNamespace
    _install_mock(monkeypatch, _recording_handler([], {"results": [{"symbol": "ATXN3"}, {"symbol": "ATXN2"}]}))
    arg = SimpleNamespace(name="symbol", value="ATX")
    result = _run(srv.complete(None, arg, None))
    assert result is not None and result.values == ["ATXN3", "ATXN2"]


def test_completion_ignores_unknown_argument():
    from types import SimpleNamespace
    result = _run(srv.complete(None, SimpleNamespace(name="color", value="red"), None))
    assert result is None
