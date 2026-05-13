import json
import re
import time
import unicodedata
import xml.etree.ElementTree as ET

import httpx

from models.schemas import PaperMetadata

_ARXIV_NS = "http://www.w3.org/2005/Atom"
_ARXIV_SEARCH = "https://export.arxiv.org/api/query"


def _parse_json(raw: str, array: bool = False) -> dict | list:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pattern = r"\[.*\]" if array else r"\{.*\}"
        match = re.search(pattern, raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return [] if array else {}


def _normalise_title(title: str) -> str:
    title = title.lower().strip()
    title = unicodedata.normalize("NFKD", title)
    title = re.sub(r"[^a-z0-9 ]", "", title)
    return re.sub(r"\s+", " ", title)


def expand_query(query: str, client) -> list[str]:
    prompt = (
        f"You are a research librarian. Given the research question below, "
        f"produce 4 concise arXiv search terms (keyword phrases, not full sentences) "
        f"that will retrieve the most relevant academic papers. "
        f"Return a JSON array of strings only, no explanation.\n\nQuery: {query}"
    )
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.3,
    )
    raw = response.choices[0].message.content or ""
    terms = _parse_json(raw, array=True)
    if not isinstance(terms, list) or not terms:
        # fallback: use original query as sole term
        return [query]
    return [str(t) for t in terms[:5]]


def search_arxiv(term: str, max_results: int = 15) -> list[PaperMetadata]:
    for attempt in range(4):
        try:
            resp = httpx.get(
                _ARXIV_SEARCH,
                params={"search_query": f"all:{term}", "max_results": max_results, "sortBy": "relevance"},
                timeout=30,
                follow_redirects=True,
            )
            if resp.status_code == 429:
                wait = 5 * (2 ** attempt)
                print(f"    arXiv rate limit hit, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            break
        except Exception:
            return []
    else:
        return []

    papers: list[PaperMetadata] = []
    try:
        root = ET.fromstring(resp.text)
    except ET.ParseError:
        return []

    for entry in root.findall(f"{{{_ARXIV_NS}}}entry"):
        def _text(tag: str) -> str:
            el = entry.find(f"{{{_ARXIV_NS}}}{tag}")
            return el.text.strip() if el is not None and el.text else ""

        raw_id = _text("id")
        # arXiv ID is the last segment of the URL: http://arxiv.org/abs/2301.00001v1
        arxiv_id = raw_id.split("/abs/")[-1].split("v")[0] if "/abs/" in raw_id else raw_id

        authors = [
            name.text.strip()
            for a in entry.findall(f"{{{_ARXIV_NS}}}author")
            for name in [a.find(f"{{{_ARXIV_NS}}}name")]
            if name is not None and name.text
        ]

        published = _text("published")
        year = int(published[:4]) if published else 0

        title = re.sub(r"\s+", " ", _text("title"))
        abstract = re.sub(r"\s+", " ", _text("summary"))

        papers.append(PaperMetadata(
            id=arxiv_id,
            title=title,
            authors=authors,
            year=year,
            abstract=abstract,
            source="arxiv",
            url=f"https://arxiv.org/abs/{arxiv_id}",
        ))

    return papers


def deduplicate(papers: list[PaperMetadata]) -> list[PaperMetadata]:
    seen: set[str] = set()
    unique: list[PaperMetadata] = []
    for p in papers:
        key = _normalise_title(p.title)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def rerank_with_deepseek(
    papers: list[PaperMetadata],
    original_query: str,
    max_papers: int,
    client,
) -> list[PaperMetadata]:
    if len(papers) <= max_papers:
        return papers

    snippets = "\n".join(
        f"[{i}] {p.title} ({p.year}): {p.abstract[:200]}"
        for i, p in enumerate(papers)
    )
    prompt = (
        f"Research question: {original_query}\n\n"
        f"Papers (index: title, abstract snippet):\n{snippets}\n\n"
        f"Return a JSON array of the {max_papers} most relevant paper indices "
        f"(integers), ordered by relevance. No explanation."
    )
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.0,
    )
    raw = response.choices[0].message.content or ""
    indices = _parse_json(raw, array=True)

    if not isinstance(indices, list) or not indices:
        return papers[:max_papers]

    selected: list[PaperMetadata] = []
    seen_ids: set[str] = set()
    for idx in indices:
        try:
            i = int(idx)
            if 0 <= i < len(papers) and papers[i].id not in seen_ids:
                selected.append(papers[i])
                seen_ids.add(papers[i].id)
        except (ValueError, TypeError):
            pass

    # fill remaining slots in original order if rerank returned too few
    for p in papers:
        if len(selected) >= max_papers:
            break
        if p.id not in seen_ids:
            selected.append(p)
            seen_ids.add(p.id)

    return selected[:max_papers]


def run(query: str, max_papers: int, client) -> list[PaperMetadata]:
    terms = expand_query(query, client)

    all_papers: list[PaperMetadata] = []
    for term in terms:
        results = search_arxiv(term, max_results=max(10, max_papers))
        all_papers.extend(results)
        time.sleep(3)  # arXiv asks for 3s between requests

    unique = deduplicate(all_papers)
    return rerank_with_deepseek(unique, query, max_papers, client)
