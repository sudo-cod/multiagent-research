import sys
from pathlib import Path

# Ensure project root is on sys.path for agent imports
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from mcp.server.fastmcp import FastMCP

from pipeline.runner import run_pipeline

_OUTPUT_DIR = _PROJECT_ROOT / "output"

mcp = FastMCP("research-agent")


@mcp.tool()
def research_topic(query: str, max_papers: int = 10) -> str:
    """
    Research an academic topic by searching arXiv, analysing papers with DeepSeek,
    and generating a structured report (executive summary + knowledge gaps).

    Args:
        query: A natural-language research question or topic.
        max_papers: How many papers to include in the analysis (default 10, max 20).
    """
    max_papers = min(max(1, max_papers), 20)
    try:
        path, content = run_pipeline(query, max_papers)
        return f"Report saved at {path}\n\n{content}"
    except Exception as exc:
        return f"Research pipeline failed: {exc}"


@mcp.tool()
def list_saved_reports(limit: int = 20) -> str:
    """List all previously generated research reports, newest first."""
    if not _OUTPUT_DIR.exists():
        return "No reports generated yet."
    reports = sorted(_OUTPUT_DIR.glob("*.md"), reverse=True)[:limit]
    if not reports:
        return "No reports generated yet."
    lines = ["Saved reports (newest first):"] + [f"  - {r}" for r in reports]
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()
