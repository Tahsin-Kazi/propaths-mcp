"""ProPaths local/stdio MCP server.

Exposes the ProPaths verified interactome graph as MCP tools that mirror the
read-only HTTP API contract (the ``reads`` tag of the FastAPI OpenAPI spec)
1:1. Each tool is a thin pass-through to the API: the value it returns IS the
API's camelCase JSON body, so tool output cannot drift from the frozen API
contract.

Transport: stdio (the default). By default it targets the hosted API at
``https://www.propaths.net``; override with the ``PROPATHS_API_URL`` env var to
point at a local server. The API's read endpoints are Postgres-only, so nothing
here ever triggers the LLM pipeline.

Run against a local API:
    PROPATHS_API_URL=http://localhost:8000 python -m propaths_mcp
"""

from __future__ import annotations

import os
from typing import Any, Optional
from urllib.parse import quote

import httpx
from mcp.server import MCPServer
from mcp.types import Completion, ToolAnnotations


def _ann(title: str) -> ToolAnnotations:
    """Read-only, idempotent, closed-world annotations for every tool.

    Signals to MCP clients that these tools are safe to call freely: they never
    mutate state, repeat calls return the same result, and they operate over a
    closed dataset (no open-ended external effects).
    """
    return ToolAnnotations(
        title=title,
        read_only_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    )

DEFAULT_API_URL = "https://www.propaths.net"
_HTTP_TIMEOUT = 30.0


def _api_base() -> str:
    """Base URL of the ProPaths read API (no trailing slash)."""
    return os.getenv("PROPATHS_API_URL", DEFAULT_API_URL).rstrip("/")


def _make_client() -> httpx.AsyncClient:
    """Construct the HTTP client. Isolated so tests can inject a MockTransport."""
    return httpx.AsyncClient(timeout=_HTTP_TIMEOUT)


async def _get(path: str, params: Optional[dict] = None) -> Any:
    """GET ``{API}{path}`` and return the parsed JSON body verbatim.

    Pass-through by design: the returned object is exactly the API response, so
    the MCP surface inherits the API's shapes with no second serialization to
    drift. Errors are always RETURNED as a structured ``{"error", "status"}``
    dict rather than raised, so the message reaches the calling agent: a 4xx/5xx
    carries the API's detail (e.g. "Protein not found"); an unreachable API
    returns ``status: null`` with a remediation hint (MCP would otherwise swallow
    a raised exception into a generic "Error executing tool" message).
    """
    url = f"{_api_base()}{path}"
    try:
        async with _make_client() as client:
            resp = await client.get(url, params=params)
    except httpx.RequestError as exc:
        return {
            "error": (
                f"Could not reach the ProPaths API at {_api_base()}. Set "
                "PROPATHS_API_URL to a running API (e.g. http://localhost:8000), "
                f"or start one with `uvicorn api.app:app`. ({exc!r})"
            ),
            "status": None,
        }

    if resp.status_code >= 400:
        detail: Optional[str] = None
        try:
            detail = resp.json().get("detail")
        except Exception:  # non-JSON error body
            detail = resp.text[:200] or None
        return {"error": detail or f"HTTP {resp.status_code}", "status": resp.status_code}

    return resp.json()


async def _get_text(path: str, params: Optional[dict] = None) -> str:
    """GET ``{API}{path}`` and return the raw text body (for exports).

    On an unreachable API or a 4xx/5xx it returns a short ``error: ...`` string
    rather than a body (never raises), so the message reaches the agent.
    """
    url = f"{_api_base()}{path}"
    try:
        async with _make_client() as client:
            resp = await client.get(url, params=params)
    except httpx.RequestError as exc:
        return (
            f"error: could not reach the ProPaths API at {_api_base()}. Set "
            f"PROPATHS_API_URL to a running API, or start one with "
            f"`uvicorn api.app:app`. ({exc!r})"
        )
    if resp.status_code >= 400:
        detail = None
        try:
            detail = resp.json().get("detail")
        except Exception:
            detail = None
        return f"error: {detail or f'HTTP {resp.status_code}'}"
    return resp.text


def _summarize_protein_page(page: dict) -> dict:
    """Project the full protein-page payload into an agent-sized overview.

    The API's protein page is frontend-shaped: it bundles every interaction with
    full mechanism/evidence prose (~700K tokens for a hub like ATXN3), which is
    unusable as a single LLM tool result. This keeps one headline row per
    interaction, resolves each edge's pathway ids to names from the page's own
    pathway subtree, and drops the heavy prose. Depth is fetched on demand via
    get_interaction.
    """
    id_to_name = {pw["id"]: pw["name"] for pw in page.get("pathways", [])}

    def edge(i: dict) -> dict:
        names: list[str] = []
        for fn in i.get("functions", []):
            name = id_to_name.get(fn.get("canonicalPathwayId"))
            if name and name not in names:
                names.append(name)
        return {
            "id": i["id"],
            "source": i["source"],
            "target": i["target"],
            "kind": i.get("kind"),
            "direction": i.get("direction"),
            "type": i.get("type"),
            "functionCount": i.get("functionCount", 0),
            "evidenceCount": i.get("evidenceCount", 0),
            "supportSummary": i.get("supportSummary", ""),
            "pathways": names,
        }

    interactions = page.get("interactions", [])
    pathways = page.get("pathways", [])
    return {
        "main": page.get("main"),
        "protein": page.get("protein"),
        "counts": {
            "interactions": len(interactions),
            "pathways": len(pathways),
            "proteins": len(page.get("proteins", [])),
        },
        "pathwayRoots": sorted(
            pw["name"] for pw in pathways if pw.get("hierarchyLevel") == 0
        ),
        "interactions": [edge(i) for i in interactions],
        "note": (
            "Overview only. For an edge's full mechanism/kinetics/evidence call "
            "get_interaction(id)."
        ),
    }


server = MCPServer(
    name="propaths",
    title="ProPaths Interactome",
    version="0.1.0",
    instructions=(
        "Read-only access to the ProPaths verified interactome graph: typed, "
        "directed, mechanistic protein interactions, per-edge kinetics, and a "
        "pathway ontology, all built from primary literature. New here? Call "
        "describe_schema (or read the propaths://schema resource) and "
        "list_interaction_types to orient. Typical flow: search_proteins to resolve "
        "a symbol, get_protein for a compact overview, then drill into an edge with "
        "get_interaction(id). list_interactions filters/sorts a protein's edges; "
        "get_interaction_between fetches a specific pair; get_pathway is pathway-first; "
        "get_highlights returns the strongest specimens; export_network dumps to "
        "Cytoscape/networkx. All tools are read-only and idempotent."
    ),
)


@server.tool(annotations=_ann("Search proteins"))
async def search_proteins(q: str, limit: int = 20) -> dict:
    """Search proteins by symbol prefix (case-insensitive).

    Returns matching symbols with HGNC id and description. Use this first to
    resolve a protein of interest, then call get_protein.
    """
    return await _get("/api/search", {"q": q, "limit": limit})


@server.tool(annotations=_ann("Get protein overview"))
async def get_protein(symbol: str) -> dict:
    """Overview map for one protein, the main entry point.

    Returns a COMPACT overview sized for an agent: protein metadata, counts,
    the top-level pathway roots, and one headline row per interaction (id,
    oriented source/target, kind, direction, type, a one-line supportSummary,
    resolved pathway names, and function/evidence counts). It deliberately omits
    the heavy per-edge mechanism and evidence prose (the full protein page is
    ~700K tokens for a hub protein).

    Drill into any row by id for full depth: get_interaction(id) for an edge's
    mechanism + kinetics + evidence.
    """
    page = await _get(f"/api/protein/{quote(symbol, safe='')}")
    if isinstance(page, dict) and "error" in page:
        return page
    return _summarize_protein_page(page)


@server.tool(annotations=_ann("Get interaction detail"))
async def get_interaction(interaction_id: str, query: Optional[str] = None) -> dict:
    """One interaction's full enriched record by id.

    Includes mechanism prose, direction, per-function effects, kinetics, and
    evidence. Pass `query` (a participating symbol) to orient source/target so
    the query protein reads as the source.
    """
    params = {"query": query} if query else None
    return await _get(f"/api/interaction/{quote(interaction_id, safe='')}", params)


@server.tool(annotations=_ann("Get pathway tree"))
async def get_pathway_tree() -> dict:
    """The full pathway scaffold as a flat node list.

    Assemble the tree client-side via each node's parentId. Use this to resolve
    the canonicalPathwayId values returned on interactions into human-readable
    pathway names.
    """
    return await _get("/api/pathways/tree")


@server.tool(annotations=_ann("Interaction between two proteins"))
async def get_interaction_between(a: str, b: str) -> dict:
    """The interaction(s) between two named proteins, oriented from `a`.

    Use this for "what does A do to B" in one call, instead of pulling
    get_protein and scanning for the partner.
    """
    return await _get(f"/api/edge/{quote(a, safe='')}/{quote(b, safe='')}")


@server.tool(annotations=_ann("List / filter interactions"))
async def list_interactions(
    symbol: str,
    kind: Optional[str] = None,
    type: Optional[str] = None,
    pathway: Optional[str] = None,
    min_evidence: int = 0,
    sort: str = "evidence",
    order: str = "desc",
    limit: int = 50,
) -> dict:
    """Filtered, sorted, headline-only list of a protein's interactions.

    kind = activates|inhibits|binds|regulates; type = direct|indirect;
    pathway = a pathway-name substring; min_evidence = minimum supporting
    papers; sort = evidence|functions|partner. Lighter than get_protein; use it
    for targeted questions ("best-evidenced inhibitory edges in ERAD"), then
    drill in with get_interaction(id).
    """
    params: dict = {"min_evidence": min_evidence, "sort": sort, "order": order, "limit": limit}
    if kind:
        params["kind"] = kind
    if type:
        params["type"] = type
    if pathway:
        params["pathway"] = pathway
    return await _get(f"/api/protein/{quote(symbol, safe='')}/interactions", params)


@server.tool(annotations=_ann("Vocabulary + counts"))
async def list_interaction_types() -> dict:
    """The controlled vocabulary with plain-language meanings and live counts:
    edge kinds, interaction types, directions, and the mechanisms present in the
    graph. Call this before filtering so you use valid values.
    """
    return await _get("/api/interaction-types")


@server.tool(annotations=_ann("Get pathway"))
async def get_pathway(pathway_id: str) -> dict:
    """A single pathway by id: the node, its ancestors and children, and the
    interactions placed in it. The pathway-first way into the graph.
    """
    return await _get(f"/api/pathway/{quote(pathway_id, safe='')}")


@server.tool(annotations=_ann("Curated highlights"))
async def get_highlights() -> dict:
    """A curated entry point: the best-evidenced interactions, ranked by
    supporting evidence. Good for a quick, strong overview.
    """
    return await _get("/api/highlights")


@server.tool(annotations=_ann("Export network"))
async def export_network(symbol: str, format: str = "tsv") -> str:
    """Export a protein's interactome as text for external tools.

    format = tsv (edge list / spreadsheet), sif or graphml (Cytoscape,
    networkx, igraph, Gephi). Edges carry their biological orientation (an
    upstream partner points into the protein), so the graph is directed.
    """
    return await _get_text(
        f"/api/protein/{quote(symbol, safe='')}/network", {"format": format}
    )


# Static guidance (no HTTP): explains the vocabulary + how to drive the tools.
_SCHEMA_GUIDE = {
    "graph": (
        "A verified protein-protein interactome built from primary literature. "
        "Interactions are typed, directed, and mechanistic. One protein (ATXN3) "
        "is fully mapped today."
    ),
    "edgeKinds": {
        "activates": "source increases target activity/level",
        "inhibits": "source decreases target activity/level",
        "binds": "physical association, no signed effect",
        "regulates": "modulates target, direction unspecified",
    },
    "interactionTypes": {
        "direct": "physical / first-order interaction",
        "indirect": "mediated through one or more intermediates",
    },
    "directions": {
        "downstream": "query acts on the partner (query -> partner)",
        "upstream": "partner acts on the query (partner -> query)",
        "bidirectional": "mutual / no single causal direction",
    },
    "orientation": (
        "Pass the query symbol to get_protein / get_interaction so source/target "
        "read outward from it."
    ),
    "flow": (
        "search_proteins -> get_protein (overview) -> get_interaction for depth. "
        "list_interactions filters; get_interaction_between fetches a specific "
        "pair; get_pathway is pathway-first; list_interaction_types shows the "
        "vocabulary; export_network dumps to Cytoscape/networkx."
    ),
    "note": "canonicalPathwayId values resolve to names via get_pathway_tree.",
}


@server.tool(annotations=_ann("Describe the graph"))
async def describe_schema() -> dict:
    """Explain the graph's vocabulary and how to use these tools: edge kinds,
    interaction types, direction semantics, orientation, and the recommended
    call flow. Static guidance that works even if the API is unreachable.
    """
    return _SCHEMA_GUIDE


# ---------------------------------------------------------------------------
# Resources: readable context a client can attach without a tool call.
# ---------------------------------------------------------------------------

@server.resource("propaths://schema", name="schema",
                 description="Graph vocabulary + tool-usage guide", mime_type="application/json")
async def schema_resource() -> dict:
    return _SCHEMA_GUIDE


@server.resource("propaths://interaction-types", name="interaction-types",
                 description="Controlled vocabulary + counts", mime_type="application/json")
async def types_resource() -> dict:
    return await _get("/api/interaction-types")


@server.resource("propaths://pathways/tree", name="pathways-tree",
                 description="Full pathway scaffold", mime_type="application/json")
async def tree_resource() -> dict:
    return await _get("/api/pathways/tree")


@server.resource("propaths://protein/{symbol}", name="protein-overview",
                 description="Compact interactome overview for one protein",
                 mime_type="application/json")
async def protein_resource(symbol: str) -> dict:
    page = await _get(f"/api/protein/{quote(symbol, safe='')}")
    if isinstance(page, dict) and "error" in page:
        return page
    return _summarize_protein_page(page)


# ---------------------------------------------------------------------------
# Prompts: reusable templates a client can surface to the user.
# ---------------------------------------------------------------------------

@server.prompt(name="profile-protein", title="Profile a protein",
               description="Summarize a protein's interactome from the graph")
def profile_protein(symbol: str) -> str:
    return (
        f'Use the ProPaths tools to profile {symbol}. Start with get_protein("{symbol}") '
        "for the overview, note the interaction-kind mix and top pathways, then call "
        "get_interaction(id) on the two or three best-evidenced edges to explain their "
        "mechanism and direction. Finish with a concise, sourced summary."
    )


@server.prompt(name="strongest-evidence", title="Strongest-evidence interactions",
               description="Find a protein's best-supported interactions")
def strongest_evidence(symbol: str) -> str:
    return (
        f'Call list_interactions("{symbol}", sort="evidence", limit=5) for the best-'
        "evidenced interactions, then get_interaction(id) on each to report the mechanism "
        "and the supporting papers (PMIDs)."
    )


@server.prompt(name="explain-pathway", title="Explain a pathway",
               description="Explain a pathway and what its members do")
def explain_pathway(pathway: str) -> str:
    return (
        f'Find the pathway matching "{pathway}" (via get_pathway_tree, or '
        'list_interactions(pathway=...)), then use get_pathway(id) to list the interactions '
        "placed in it and explain the biology in plain language."
    )


# ---------------------------------------------------------------------------
# Completion: autocomplete protein symbols for prompt args + the protein
# resource template (propaths://protein/{symbol}).
# ---------------------------------------------------------------------------

@server.completion()
async def complete(ref, argument, context) -> Optional[Completion]:
    if argument.name in ("symbol", "protein") and (argument.value or "").strip():
        try:
            result = await _get("/api/search", {"q": argument.value, "limit": 15})
        except Exception:
            return None
        if isinstance(result, dict) and result.get("results"):
            return Completion(values=[r["symbol"] for r in result["results"]], has_more=False)
    return None


def main() -> None:
    """Console entry point: run the MCP server over stdio."""
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
