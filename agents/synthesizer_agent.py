import json
import re

from models.schemas import PaperAnalysis, Synthesis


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


def _summarise_analyses(analyses: list[PaperAnalysis]) -> str:
    lines: list[str] = []
    for a in analyses:
        contrib = "; ".join(a.contributions[:3])
        results = "; ".join(a.key_results[:3])
        lines.append(f"- [{a.title}] Contributions: {contrib}. Results: {results}.")
    return "\n".join(lines)


def run(analyses: list[PaperAnalysis], query: str, client) -> Synthesis:
    if not analyses:
        return Synthesis()

    summary = _summarise_analyses(analyses)
    prompt = (
        f"You are a research analyst. Given the following summaries of academic papers "
        f"on the topic '{query}', synthesise the findings across papers.\n\n"
        f"Return a JSON object with exactly these keys:\n"
        f"- major_themes: list of strings (3-5 dominant themes across all papers)\n"
        f"- consensus_points: list of strings (findings multiple papers agree on, 2-4 items)\n"
        f"- contradictions: list of strings (areas where papers disagree or conflict, 1-3 items)\n"
        f"- knowledge_gaps: list of strings (important open questions not addressed, 3-5 items)\n"
        f"- future_directions: list of strings (promising future research directions, 3-5 items)\n\n"
        f"Return valid JSON only, no explanation.\n\n"
        f"Paper summaries:\n{summary}"
    )
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are an expert research analyst. Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=2048,
            temperature=0.3,
        )
        raw = response.choices[0].message.content or ""
        data = _parse_json(raw)
    except Exception:
        data = {}

    return Synthesis(
        major_themes=data.get("major_themes", []),
        consensus_points=data.get("consensus_points", []),
        contradictions=data.get("contradictions", []),
        knowledge_gaps=data.get("knowledge_gaps", []),
        future_directions=data.get("future_directions", []),
    )
