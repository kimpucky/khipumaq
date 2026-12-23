"""Read-only MCP server over the episodic store.

No write tool: episodes are written only by session ingestion, never by the
instance reaching for the store. Usage telemetry (`events.jsonl` and the
`queries` collection) is disabled.

The server says one sentence about itself at start (spec D5), rebuilt from
the store: what it holds, how fresh it is, and when to reach for it.

Run for dogfooding:  uv run python -m khipumaq.mcp_server   (stdio transport)
"""

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import ToolAnnotations

from khipumaq.db import get_database, person
from khipumaq.describe import SERVER_NAME
from khipumaq.describe import describe as _describe
from khipumaq.describe import instructions as _instructions
from khipumaq.describe import project_label
from khipumaq.history import QueryHistory
from khipumaq.recall import recall as _recall
from khipumaq.search import search as _search


def _self_description() -> str:
    """The one sentence the server says about itself (spec D5), rebuilt from
    the store at every start. If the store cannot be reached, say that rather
    than say nothing: the tools below will fail the same way."""
    try:
        return _instructions(get_database(), person=person())
    except Exception as exc:  # noqa: BLE001 — any failure is worth naming
        return (
            f"{SERVER_NAME} could not reach its episode store at start "
            f"({type(exc).__name__}: {exc}); search() and recall() will fail "
            "until that is fixed."
        )


mcp = FastMCP(SERVER_NAME, instructions=_self_description())
history = QueryHistory(get_database, project=project_label())
TOP_LABELS = 30  # describe's default: enough to pick a scope, without the long tail


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def search(
    query: str,
    scope: str = "all",
    limit: int = 10,
    since: str | None = None,
    until: str | None = None,
    match: str = "any",
    offset: int = 0,
    ctx: Context | None = None,
) -> dict:
    """Search every prior session's turns: the user's own words and the
    assistant's full responses, from Claude Code and Codex sessions on every
    machine where khipumaq is installed, keyed by project label. Use it before
    asking what happened, what was decided, or what a prior instance answered.
    `scope` restricts to one project label (see `describe`); "all" searches
    everything except opt-in labels such as "claude-ai-chat" (the user's past
    claude.ai chats), which a search reaches only by naming them as `scope`.
    `since`/`until` are ISO dates bounding the episode timestamp;
    a week or a month usually cuts the candidates by an order of magnitude.
    Returns {"total": N, "total_all": M, "hits": [...]}: `total` is how many
    episodes hold any query word, `total_all` how many hold every one. Hits are
    ranked over any word; if `total_all` is in the thousands, narrow with
    `scope` or `since` rather than trust the top ten, and if it is 0, the
    words never met in one turn, so try fewer. Hits carry `key`, `score`, `ts`,
    `experiment_label`, `source_file`, and a 200-char snippet; pass `key` to
    `recall` for the whole episode. Each hit's `matched_terms` says which
    query words it holds; `match="all"` returns only episodes holding every
    word. Replies to one prompt in one session are one hit; the others are in
    `same_prompt_keys`. `offset` continues the same search (use
    `searched.next_offset`), and every page carries `searched`: the scope,
    window and labels it could not reach, with `opt_in_matches` counting how
    many episodes in each opt-in archive would have matched, i.e. what a
    fruitless search ruled out and where else to look."""
    return _search(
        get_database(),
        query,
        scope=scope,
        limit=limit,
        since=since,
        until=until,
        match=match,
        offset=offset,
    )


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def recall(key: str, context: int = 0, ctx: Context | None = None) -> dict | None:
    """Read one episode in full by the `key` from a search hit: the user's
    message, the assistant's whole response, timestamp, model, project label,
    host, and source file. Null if no episode has that key. `then` shows what
    the same session said next (`turns`, and `more` for the rest): read it
    before relying on a claim, because sessions often correct themselves
    minutes later without the earlier turn saying so. `context=N` adds
    `before`: the N exchanges that preceded it in the same session, each with
    its own `key`, often where the user's own words are."""
    return _recall(get_database(), key, context=context)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def describe(all_labels: bool = False, ctx: Context | None = None) -> dict:
    """What the store holds: episode count, the largest project labels and
    hosts by episode count, and the oldest/newest timestamps. Read-only; use it
    to pick a `scope` for `search` or to check whether ingestion is current.
    Shows the 30 largest labels and declares the rest in `labels_omitted`;
    `all_labels=true` lists every one."""
    stats = _describe(get_database())
    rest = stats["labels"][TOP_LABELS:]
    if all_labels or not rest:
        return stats
    return {**stats, "labels": stats["labels"][:TOP_LABELS],
            "labels_omitted": {"labels": len(rest), "episodes": sum(l["count"] for l in rest),
                               "how": "describe(all_labels=true) lists every label"}}


if __name__ == "__main__":
    mcp.run()
