import os
import re
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Add project root to sys.path so agent imports work when run directly
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents import analyzer_agent, fetcher_agent, search_agent, synthesizer_agent, writer_agent

_OUTPUT_DIR = _PROJECT_ROOT / "output"


def _init_client() -> OpenAI:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set in environment")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


def _save_report(query: str, report_md: str) -> Path:
    _OUTPUT_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", query.lower().strip())[:50].strip("-")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = _OUTPUT_DIR / f"{slug}-{timestamp}.md"
    path.write_text(report_md, encoding="utf-8")
    return path


def run_pipeline(query: str, max_papers: int = 10) -> tuple[Path, str]:
    client = _init_client()

    print(f"\n🔍 [1/5] Searching arXiv for: {query!r}")
    papers = search_agent.run(query, max_papers, client)
    if not papers:
        raise RuntimeError(f"No papers found on arXiv for query: {query!r}")
    print(f"    Found {len(papers)} papers.")

    print(f"📥 [2/5] Fetching content for {len(papers)} papers...")
    enriched = fetcher_agent.run(papers)
    pdf_count = sum(1 for p in enriched if p.fetch_method == "arxiv_pdf")
    chunk_counts = [len(p.full_text) for p in enriched]
    avg_chunks = sum(chunk_counts) // len(chunk_counts) if chunk_counts else 0
    print(f"    {pdf_count}/{len(enriched)} papers have full PDF text ({avg_chunks} chunks avg).")

    print("🔬 [3/5] Analysing papers with DeepSeek...")
    analyses = analyzer_agent.run(enriched, client)
    print(f"    Analysed {len(analyses)} papers.")

    print("🧩 [4/5] Synthesising findings...")
    synthesis = synthesizer_agent.run(analyses, query, client)
    print(f"    Identified {len(synthesis.knowledge_gaps)} knowledge gaps.")

    print("✍️  [5/5] Writing report...")
    report_md = writer_agent.run(analyses, synthesis, query, client)

    path = _save_report(query, report_md)
    print(f"\n✅ Report saved: {path}\n")
    return path, report_md


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "retrieval augmented generation"
    run_pipeline(q, max_papers=3)
