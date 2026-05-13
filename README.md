# Research Agent

An academic research tool that takes a natural-language question, searches arXiv, analyses the retrieved papers using DeepSeek, and produces a structured markdown report — all exposed as an MCP server that any MCP-compatible client (Claude Desktop, MCP Inspector) can call.

---

## Example Output

**Query:** `"transformer attention mechanisms"`

**Report:**
```
## Executive Summary

Recent research has established diffusion models as a powerful paradigm for protein
conformation generation... [1] shows that force-guided SE(3) diffusion models reduce
deviations from equilibrium distributions...

## Knowledge Gaps & Future Directions

### Open Questions
- Generalizability of force-guided priors across diverse protein families [1]
...

## References
[1] ConfDiff: ... arXiv: 2308.01413
[2] Str2Str: ... arXiv: 2306.03111
```

---

## Architecture

The system is a sequential multi-agent pipeline exposed via FastMCP. Five specialized agents each handle one stage; the orchestrator wires them together and exposes the result as two MCP tools.

```
User query (via MCP tool)
        │
        ▼
┌───────────────────┐
│   Search Agent    │  Expands query with DeepSeek → searches arXiv API
│                   │  → deduplicates → reranks with DeepSeek
└────────┬──────────┘
         │  list[PaperMetadata]
         ▼
┌───────────────────┐
│   Fetcher Agent   │  Downloads arXiv PDFs via httpx + pdfplumber
│  (LlamaIndex      │  SentenceSplitter chunks text at sentence boundaries
│   SentenceSplit)  │  Falls back to abstract HTML if PDF unavailable
└────────┬──────────┘
         │  list[EnrichedPaper]  (full_text = list of ~512-token chunks)
         ▼
┌───────────────────┐
│  Analyzer Agent   │  One DeepSeek call per paper
│                   │  Extracts: contributions, methodology,
│                   │  key results, limitations
└────────┬──────────┘
         │  list[PaperAnalysis]
         ▼
┌───────────────────┐
│ Synthesizer Agent │  Single DeepSeek call across all analyses
│                   │  Identifies: major themes, consensus,
│                   │  contradictions, knowledge gaps, future directions
└────────┬──────────┘
         │  Synthesis
         ▼
┌───────────────────┐
│   Writer Agent    │  Single DeepSeek call
│                   │  Writes report with inline citations [1],[2,3]
│                   │  Appends APA-style References section
└────────┬──────────┘
         │  markdown string
         ▼
  Saved to output/
  Returned via MCP
```

### DeepSeek call budget (10 papers)

| Stage | Calls |
|---|---|
| Query expansion | 1 |
| Reranking | 1 |
| Analysis (per paper) | 10 |
| Synthesis | 1 |
| Report writing | 1 |
| **Total** | **14** |

---

## Project Structure

```
research_agent/
├── pyproject.toml              dependencies
├── .env                        DEEPSEEK_API_KEY
│
├── models/
│   └── schemas.py              shared dataclasses (PaperMetadata, EnrichedPaper,
│                               PaperAnalysis, Synthesis)
│
├── agents/
│   ├── search_agent.py         arXiv search + DeepSeek query expansion & reranking
│   ├── fetcher_agent.py        PDF download, LlamaIndex sentence chunking
│   ├── analyzer_agent.py       per-paper DeepSeek analysis
│   ├── synthesizer_agent.py    cross-paper synthesis via DeepSeek
│   └── writer_agent.py         markdown report writer with citations
│
├── pipeline/
│   └── runner.py               sequential orchestrator connecting all agents
│
├── orchestrator/
│   └── server.py               FastMCP server — exposes 2 MCP tools
│
└── output/                     generated reports (auto-created)
```

### Data flow between agents

```python
PaperMetadata:   id, title, authors, year, abstract, source, url
                 └─► fetcher enriches to ▼
EnrichedPaper:   + full_text: list[str]   # sentence-aware chunks (~512 tokens each)
                 + fetch_method           # "arxiv_pdf" | "abstract_only" | "none"
                 └─► analyzer produces ▼
PaperAnalysis:   paper_id, title, contributions, methodology, key_results, limitations
                 └─► synthesizer produces ▼
Synthesis:       major_themes, consensus_points, contradictions,
                 knowledge_gaps, future_directions
```

---

## MCP Tools

### `research_topic(query, max_papers=10)`

Runs the full pipeline for a research question. Returns the markdown report.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `query` | string | required | Natural-language research question or topic |
| `max_papers` | int | 10 | Papers to analyse (max 20) |

**Runtime:** ~1 min for 3 papers, ~3 min for 10 papers.

### `list_saved_reports(limit=20)`

Lists previously generated reports in `output/`, newest first.

---

## Setup

**1. Clone and create venv**
```bash
cd research_agent
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .
```

**2. Add your DeepSeek API key to `.env`**
```
DEEPSEEK_API_KEY=your_key_here
```

**3. Test from the command line**
```bash
python pipeline/runner.py "diffusion models protein folding"
# Report saved to output/
```

**4. Start the MCP server**
```bash
.venv/bin/mcp dev orchestrator/server.py
# Open http://localhost:6274 in your browser
```

**5. Or add to Claude Desktop** (`~/Library/Application Support/Claude/claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "research-agent": {
      "command": "/Users/helgacelia/Documents/research_agent/.venv/bin/python",
      "args": ["/Users/helgacelia/Documents/research_agent/orchestrator/server.py"]
    }
  }
}
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `mcp[cli]` | FastMCP server framework |
| `openai` | DeepSeek API client (OpenAI-compatible) |
| `httpx` | arXiv API and PDF downloads |
| `pdfplumber` | PDF text extraction |
| `llama-index-core` | Sentence-aware text chunking (`SentenceSplitter`) |
| `python-dotenv` | Environment variable loading |

---

## Design Decisions

**Why DeepSeek?** OpenAI-compatible API at significantly lower cost per token — important since a 10-paper run makes 14 LLM calls.

**Why LlamaIndex only for chunking?** The `SentenceSplitter` replaces dumb character truncation with sentence-boundary-aware splitting. We don't use LlamaIndex's vector stores, query engines, or agent framework — those would add complexity without benefit for an on-demand pipeline.

**Why arXiv only?** Free, no API key required, full PDF access, and covers most ML/CS/physics research. Semantic Scholar was considered but removed to keep the dependency surface small.

**Why sequential agents instead of parallel?** The pipeline stages are strictly dependent (you can't analyse before fetching). Within the analysis stage, papers are independent and could be parallelised, but sequential calls avoid rate-limiting issues with DeepSeek.
