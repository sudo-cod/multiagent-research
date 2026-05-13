from models.schemas import PaperAnalysis, Synthesis


def _build_reference_list(analyses: list[PaperAnalysis]) -> tuple[str, str]:
    """Return (numbered ref list for prompt, markdown References section for report)."""
    prompt_lines: list[str] = []
    md_lines: list[str] = ["## References", ""]
    for i, a in enumerate(analyses, 1):
        url = f"https://arxiv.org/abs/{a.paper_id}"
        prompt_lines.append(f"[{i}] {a.title} — {url}")
        md_lines.append(f"[{i}] {a.title}. arXiv: [{a.paper_id}]({url})")
    return "\n".join(prompt_lines), "\n".join(md_lines)


def _format_analyses_for_prompt(analyses: list[PaperAnalysis]) -> str:
    lines: list[str] = []
    for i, a in enumerate(analyses, 1):
        lines.append(f"[{i}] **{a.title}**")
        lines.append(f"  Contributions: {'; '.join(a.contributions[:3])}")
        lines.append(f"  Results: {'; '.join(a.key_results[:3])}")
        lines.append(f"  Limitations: {'; '.join(a.limitations[:2])}")
    return "\n".join(lines)


def run(analyses: list[PaperAnalysis], synthesis: Synthesis, query: str, client) -> str:
    ref_prompt, ref_section = _build_reference_list(analyses)
    analyses_block = _format_analyses_for_prompt(analyses)

    themes = "\n".join(f"- {t}" for t in synthesis.major_themes)
    consensus = "\n".join(f"- {c}" for c in synthesis.consensus_points)
    contradictions = "\n".join(f"- {c}" for c in synthesis.contradictions)
    gaps = "\n".join(f"- {g}" for g in synthesis.knowledge_gaps)
    directions = "\n".join(f"- {d}" for d in synthesis.future_directions)

    prompt = (
        f"You are a scientific writer. Write a structured research report for the topic:\n"
        f"**{query}**\n\n"
        f"IMPORTANT: Cite papers using inline bracketed numbers like [1], [2], [1,3] "
        f"whenever you make a specific claim derived from a paper. "
        f"Every factual statement in the Executive Summary must have at least one citation. "
        f"Do NOT add a References section — it will be appended automatically.\n\n"
        f"The report must contain exactly these two top-level sections (use ## headings):\n\n"
        f"## Executive Summary\n"
        f"2-3 paragraphs covering the research landscape, state of the field, "
        f"and most important findings — with inline citations throughout.\n\n"
        f"## Knowledge Gaps & Future Directions\n"
        f"1-2 sentence prose intro, then:\n"
        f"### Open Questions\n"
        f"Bulleted list with citations where applicable.\n"
        f"### Promising Directions\n"
        f"Bulleted list with citations where applicable.\n\n"
        f"--- REFERENCES (use these numbers for citations) ---\n"
        f"{ref_prompt}\n\n"
        f"--- ANALYSIS DATA ---\n\n"
        f"Major themes:\n{themes}\n\n"
        f"Consensus:\n{consensus}\n\n"
        f"Contradictions:\n{contradictions}\n\n"
        f"Knowledge gaps:\n{gaps}\n\n"
        f"Future directions:\n{directions}\n\n"
        f"Per-paper analyses:\n{analyses_block}\n\n"
        f"--- END DATA ---\n\n"
        f"Write the report now. Use clear, formal academic prose."
    )

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "You are a scientific writer producing academic research reports with proper citations."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=4096,
        temperature=0.4,
    )

    body = response.choices[0].message.content or "Report generation failed."
    return f"{body}\n\n{ref_section}"
