from dataclasses import dataclass, field


@dataclass
class PaperMetadata:
    id: str
    title: str
    authors: list[str]
    year: int
    abstract: str
    source: str  # "arxiv"
    url: str


@dataclass
class EnrichedPaper(PaperMetadata):
    full_text: list[str] = field(default_factory=list)  # sentence-aware chunks
    fetch_method: str = "none"  # "arxiv_pdf" | "abstract_only" | "none"


@dataclass
class PaperAnalysis:
    paper_id: str
    title: str
    contributions: list[str] = field(default_factory=list)
    methodology: str = ""
    key_results: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


@dataclass
class Synthesis:
    major_themes: list[str] = field(default_factory=list)
    consensus_points: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    knowledge_gaps: list[str] = field(default_factory=list)
    future_directions: list[str] = field(default_factory=list)
