import io
import re
import time

import httpx
import pdfplumber
from llama_index.core.node_parser import SentenceSplitter

from models.schemas import EnrichedPaper, PaperMetadata

_MAX_PAGES = 8          # extract more pages now that chunking controls size
_CHUNK_SIZE = 512       # tokens per chunk
_CHUNK_OVERLAP = 64     # token overlap between chunks
_MAX_CHUNKS = 20        # cap total chunks sent to analyzer (~10K tokens)
_CONNECT_TIMEOUT = 8
_READ_TIMEOUT = 15

_splitter = SentenceSplitter(chunk_size=_CHUNK_SIZE, chunk_overlap=_CHUNK_OVERLAP)


def _get(url: str, headers: dict | None = None) -> httpx.Response | None:
    try:
        resp = httpx.get(
            url,
            headers=headers or {},
            timeout=httpx.Timeout(_READ_TIMEOUT, connect=_CONNECT_TIMEOUT),
            follow_redirects=True,
        )
        resp.raise_for_status()
        return resp
    except Exception:
        return None


def _fetch_abstract_html(paper: PaperMetadata) -> str:
    resp = _get(f"https://arxiv.org/abs/{paper.id}")
    if resp is None:
        return paper.abstract
    try:
        html = resp.text
        start = html.find('class="abstract mathjax"')
        if start == -1:
            start = html.find('class="abstract"')
        if start == -1:
            return paper.abstract
        start = html.find(">", start) + 1
        end = html.find("</blockquote>", start)
        raw = html[start:end].strip()
        clean = re.sub(r"<[^>]+>", "", raw).strip()
        return clean if clean else paper.abstract
    except Exception:
        return paper.abstract


def chunk_text(text: str) -> list[str]:
    """Split text into sentence-aware chunks using LlamaIndex SentenceSplitter."""
    if not text.strip():
        return []
    return _splitter.split_text(text)[:_MAX_CHUNKS]


def fetch_arxiv_pdf(paper: PaperMetadata) -> tuple[list[str], str]:
    """Return (chunks, fetch_method). Falls back to abstract on any failure."""
    pdf_url = f"https://arxiv.org/pdf/{paper.id}.pdf"
    resp = _get(pdf_url, headers={"User-Agent": "research-agent/1.0 (academic use)"})

    if resp is None or not resp.content:
        text = _fetch_abstract_html(paper)
        return chunk_text(text), "abstract_only"

    try:
        text_parts: list[str] = []
        with pdfplumber.open(io.BytesIO(resp.content)) as pdf:
            for page in pdf.pages[:_MAX_PAGES]:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)
        full_text = "\n".join(text_parts).strip()
        if not full_text:
            return chunk_text(paper.abstract), "abstract_only"
        return chunk_text(full_text), "arxiv_pdf"
    except Exception:
        return chunk_text(paper.abstract), "abstract_only"


def run(papers: list[PaperMetadata]) -> list[EnrichedPaper]:
    enriched: list[EnrichedPaper] = []
    for paper in papers:
        chunks, method = fetch_arxiv_pdf(paper)
        enriched.append(EnrichedPaper(
            id=paper.id,
            title=paper.title,
            authors=paper.authors,
            year=paper.year,
            abstract=paper.abstract,
            source=paper.source,
            url=paper.url,
            full_text=chunks,
            fetch_method=method,
        ))
        time.sleep(0.3)
    return enriched
