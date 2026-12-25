"""Optional stdio MCP interface. Accept inline source only, without compilation."""
from pathlib import Path
import tempfile

from .developer_tools import macro_schema, source_structure
from .diagnostics import warnings


def lint_text(source: str) -> dict:
    """Parse inline Hy without running a user program or expanding its macros."""
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "snippet.hy"
        path.write_text(source, encoding="utf-8")
        result = source_structure(path)
        if result["ok"]:
            result["warnings"] = warnings(path)
        return result


def serve():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise RuntimeError("Install lispyn[agents] for the MCP server") from exc
    service = FastMCP("Lispyn")
    service.tool()(macro_schema)
    service.tool()(lint_text)
    service.run(transport="stdio")
