import json
import re

from models.schemas import EnrichedPaper, PaperAnalysis

_FALLBACK = ["analysis failed"]


def _parse_json(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {}


def analyze_paper(paper: EnrichedPaper, client) -> PaperAnalysis:
    content_block = "\n\n---\n\n".join(paper.full_text) if paper.full_text else paper.abstract
    prompt = (
        f"Analyse this academic paper and return a JSON object with exactly these keys:\n"
        f"- contributions: list of strings (key novel contributions, 2-5 items)\n"
        f"- methodology: string (brief description of the approach/methods used)\n"
        f"- key_results: list of strings (main quantitative or qualitative findings, 2-5 items)\n"
        f"- limitations: list of strings (acknowledged or obvious limitations, 1-3 items)\n\n"
        f"Return valid JSON only, no explanation.\n\n"
        f"Title: {paper.title}\n"
        f"Abstract: {paper.abstract}\n"
        f"Content excerpt:\n{content_block}"
    )
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.2,
        )
        raw = response.choices[0].message.content or ""
        data = _parse_json(raw)
    except Exception:
        data = {}

    return PaperAnalysis(
        paper_id=paper.id,
        title=paper.title,
        contributions=data.get("contributions", _FALLBACK),
        methodology=data.get("methodology", ""),
        key_results=data.get("key_results", _FALLBACK),
        limitations=data.get("limitations", _FALLBACK),
    )


def run(papers: list[EnrichedPaper], client) -> list[PaperAnalysis]:
    return [analyze_paper(p, client) for p in papers]
