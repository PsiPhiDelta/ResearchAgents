from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlencode
import xml.etree.ElementTree as ET

from profile_builder import ArxivHtmlClient, BuildProfiler, InspireClient, _read_url_text

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


@dataclass
class RecommendationConfig:
    inspire_url: str
    state_dir: Path
    recent_papers_n: int
    paper_html_max_chars: int
    rag_chunk_chars: int
    rag_chunk_overlap_chars: int
    rag_top_k: int
    recommend_top_n: int
    recommend_max_candidates: int
    recommend_min_score: float
    recommend_min_profile_score: float
    html_rerank_top_n: int
    category_limit: int
    days_back: int


@dataclass
class RagChunk:
    chunk_id: str
    arxiv_id: str
    title: str
    categories: list[str]
    text: str
    token_counts: dict[str, float]


@dataclass
class RagIndex:
    generated_at_utc: str
    source_arxiv_ids: list[str]
    chunk_count: int
    chunks: list[RagChunk]


@dataclass
class CandidatePaper:
    arxiv_id: str
    title: str
    abstract: str
    categories: list[str]
    published: str
    url: str
    html_text: str = ""


class ProfileDataLoader:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir

    def load_profile(self) -> dict[str, Any]:
        path = self.state_dir / "profile.json"
        return json.loads(path.read_text(encoding="utf-8"))


class RagIndexStore:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir

    def rag_index_path(self) -> Path:
        return self.state_dir / "rag_index.json"

    def recommendations_path(self) -> Path:
        return self.state_dir / "today_recommendations.json"

    def recommendations_summary_path(self) -> Path:
        return self.state_dir / "today_recommendations_summary.md"

    def load_rag_index(self) -> RagIndex | None:
        path = self.rag_index_path()
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        chunks = [
            RagChunk(
                chunk_id=str(item.get("chunk_id", "")),
                arxiv_id=str(item.get("arxiv_id", "")),
                title=str(item.get("title", "")),
                categories=[str(cat) for cat in item.get("categories", []) if isinstance(cat, str)],
                text=str(item.get("text", "")),
                token_counts={str(k): float(v) for k, v in item.get("token_counts", {}).items()},
            )
            for item in raw.get("chunks", [])
            if isinstance(item, dict)
        ]
        return RagIndex(
            generated_at_utc=str(raw.get("generated_at_utc", "")),
            source_arxiv_ids=[str(x) for x in raw.get("source_arxiv_ids", [])],
            chunk_count=int(raw.get("chunk_count", len(chunks))),
            chunks=chunks,
        )

    def save_rag_index(self, rag_index: RagIndex) -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self.rag_index_path()
        path.write_text(json.dumps(asdict(rag_index), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def save_recommendations(self, payload: dict[str, Any]) -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self.recommendations_path()
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def save_recommendations_summary(self, content: str) -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self.recommendations_summary_path()
        path.write_text(content, encoding="utf-8")
        return path


class RagTextProcessor:
    TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[-+][a-zA-Z0-9]+)*")
    STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "both",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "here",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "more",
        "most",
        "not",
        "of",
        "on",
        "only",
        "or",
        "our",
        "that",
        "the",
        "their",
        "them",
        "these",
        "they",
        "this",
        "those",
        "to",
        "using",
        "we",
        "were",
        "what",
        "when",
        "which",
        "while",
        "with",
        "would",
    }
    NOISE_TOKENS = {
        "ii",
        "iii",
        "iv",
        "vi",
        "vii",
        "viii",
        "ix",
        "fig",
        "figure",
        "table",
        "appendix",
        "introduction",
        "conclusion",
        "conclusions",
        "acknowledgments",
        "results",
        "methods",
        "discussion",
    }

    def tokenize(self, text: str) -> list[str]:
        tokens = [token.lower() for token in self.TOKEN_PATTERN.findall(text or "")]
        return [
            token
            for token in tokens
            if not token.isdigit()
            and len(token) >= 3
            and token not in self.STOPWORDS
            and token not in self.NOISE_TOKENS
        ]

    def token_counts(self, text: str) -> dict[str, float]:
        counts: dict[str, float] = {}
        for token in self.tokenize(text):
            counts[token] = counts.get(token, 0.0) + 1.0
        return counts

    def chunk_text(self, text: str, *, chunk_chars: int, overlap_chars: int) -> list[str]:
        cleaned = " ".join((text or "").split())
        if not cleaned:
            return []
        step = max(1, int(chunk_chars) - int(overlap_chars))
        chunks: list[str] = []
        index = 0
        while index < len(cleaned):
            chunk = cleaned[index : index + int(chunk_chars)]
            if len(chunk.strip()) >= 250:
                chunks.append(chunk)
            index += step
        return chunks

    def cosine_similarity(self, left: dict[str, float], right: dict[str, float]) -> float:
        if not left or not right:
            return 0.0
        dot = 0.0
        for token, value in left.items():
            dot += value * right.get(token, 0.0)
        left_norm = sum(value * value for value in left.values()) ** 0.5
        right_norm = sum(value * value for value in right.values()) ** 0.5
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return dot / (left_norm * right_norm)


class RagIndexBuilder:
    def __init__(
        self,
        *,
        config: RecommendationConfig,
        inspire_client: InspireClient,
        arxiv_client: ArxivHtmlClient,
        text_processor: RagTextProcessor,
    ) -> None:
        self.config = config
        self.inspire_client = inspire_client
        self.arxiv_client = arxiv_client
        self.text_processor = text_processor

    def build(self, recent_arxiv_ids: list[str]) -> RagIndex:
        author_id = self.inspire_client.resolve_author_id()
        if not author_id:
            return RagIndex(generated_at_utc=_now_utc_iso(), source_arxiv_ids=[], chunk_count=0, chunks=[])

        hits = self.inspire_client.fetch_recent_literature(
            author_id,
            size=max(40, len(recent_arxiv_ids) * 3, self.config.recent_papers_n * 3),
        )

        recent_set = set(recent_arxiv_ids)
        chunks: list[RagChunk] = []
        for hit in hits:
            metadata = hit.get("metadata", {}) if isinstance(hit.get("metadata", {}), dict) else {}
            eprints = metadata.get("arxiv_eprints", [])
            if not isinstance(eprints, list) or not eprints:
                continue
            arxiv_id = str(eprints[0].get("value", "")).strip()
            if not arxiv_id or arxiv_id not in recent_set:
                continue

            titles = metadata.get("titles", [])
            title = str(titles[0].get("title", "")).strip() if isinstance(titles, list) and titles else ""
            abstracts = metadata.get("abstracts", [])
            abstract = str(abstracts[0].get("value", "")).strip() if isinstance(abstracts, list) and abstracts else ""
            html_text = self.arxiv_client.fetch_html_text(arxiv_id)
            if not html_text:
                continue

            categories: list[str] = []
            eprint_categories = eprints[0].get("categories", []) if isinstance(eprints[0], dict) else []
            if isinstance(eprint_categories, list):
                for item in eprint_categories:
                    if isinstance(item, str) and item.strip():
                        categories.append(item.strip())

            source_text = " ".join(part for part in [title, abstract, html_text] if part)
            raw_chunks = self.text_processor.chunk_text(
                source_text,
                chunk_chars=self.config.rag_chunk_chars,
                overlap_chars=self.config.rag_chunk_overlap_chars,
            )
            for index, chunk_text in enumerate(raw_chunks):
                chunks.append(
                    RagChunk(
                        chunk_id=f"{arxiv_id}:{index}",
                        arxiv_id=arxiv_id,
                        title=title or f"arXiv:{arxiv_id}",
                        categories=categories,
                        text=chunk_text,
                        token_counts=self.text_processor.token_counts(chunk_text),
                    )
                )

        return RagIndex(
            generated_at_utc=_now_utc_iso(),
            source_arxiv_ids=list(recent_arxiv_ids),
            chunk_count=len(chunks),
            chunks=chunks,
        )


class TodayArxivClient:
    def __init__(self, *, max_candidates: int, category_limit: int, days_back: int) -> None:
        self.max_candidates = max_candidates
        self.category_limit = category_limit
        self.days_back = days_back

    def fetch_today_candidates(self, categories: list[str]) -> list[CandidatePaper]:
        selected_categories = [cat for cat in categories[: self.category_limit] if cat]
        if not selected_categories:
            return []

        search_query = " OR ".join(f"cat:{cat}" for cat in selected_categories)
        params = {
            "search_query": search_query,
            "start": 0,
            "max_results": int(self.max_candidates),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        xml_text = _read_url_text(f"{ARXIV_API_URL}?{urlencode(params)}", timeout_seconds=30)
        root = ET.fromstring(xml_text)

        now_utc = datetime.now(timezone.utc)
        earliest_allowed = (now_utc - timedelta(days=max(1, self.days_back))).date()
        out: list[CandidatePaper] = []
        for entry in root.findall("atom:entry", ATOM_NS):
            paper = self._parse_entry(entry)
            if not paper:
                continue
            published_date = self._published_date(paper.published)
            if published_date is None or published_date < earliest_allowed:
                continue
            out.append(paper)
        return out

    def _parse_entry(self, entry: ET.Element) -> CandidatePaper | None:
        entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").split())
        abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").split())
        published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "").strip()
        categories = [item.attrib.get("term", "").strip() for item in entry.findall("atom:category", ATOM_NS)]
        categories = [item for item in categories if item]

        if not entry_id or not title:
            return None

        arxiv_id = entry_id.rstrip("/").split("/")[-1]
        return CandidatePaper(
            arxiv_id=arxiv_id,
            title=title,
            abstract=abstract,
            categories=categories,
            published=published,
            url=entry_id,
        )

    def _published_date(self, published: str) -> datetime.date | None:
        if not published:
            return None
        try:
            return datetime.fromisoformat(published.replace("Z", "+00:00")).date()
        except ValueError:
            return None


class RagRetriever:
    def __init__(self, *, rag_index: RagIndex, profile: dict[str, Any], text_processor: RagTextProcessor, top_k: int) -> None:
        self.rag_index = rag_index
        self.profile = profile
        self.text_processor = text_processor
        self.top_k = top_k
        self.idf = self._build_idf()
        self.profile_counts = self._build_profile_counts()
        self.profile_phrases = self._build_profile_phrases()

    def _build_idf(self) -> dict[str, float]:
        doc_count = max(1, len(self.rag_index.chunks))
        freqs: dict[str, int] = {}
        for chunk in self.rag_index.chunks:
            for token in chunk.token_counts.keys():
                freqs[token] = freqs.get(token, 0) + 1
        return {
            token: max(0.1, 1.0 + math.log(doc_count / (1.0 + freq)))
            for token, freq in freqs.items()
        }

    def _weighted_counts(self, counts: dict[str, float]) -> dict[str, float]:
        return {
            token: value * self.idf.get(token, 1.0)
            for token, value in counts.items()
        }

    def _build_profile_counts(self) -> dict[str, float]:
        research_profile = self.profile.get("research_profile", {})
        if not isinstance(research_profile, dict):
            return {}
        text_parts: list[str] = []
        for key in (
            "focus_terms",
            "methods_formalisms",
            "systems_topics",
        ):
            value = research_profile.get(key, [])
            if isinstance(value, str):
                text_parts.append(value)
            elif isinstance(value, list):
                text_parts.extend(str(item) for item in value if isinstance(item, str))
        return self._weighted_counts(self.text_processor.token_counts(" ".join(text_parts)))

    def _build_profile_phrases(self) -> list[tuple[str, float]]:
        research_profile = self.profile.get("research_profile", {})
        if not isinstance(research_profile, dict):
            return []

        weighted_fields = (
            ("focus_terms", 3.0),
            ("systems_topics", 2.4),
            ("methods_formalisms", 1.8),
        )
        phrases: list[tuple[str, float]] = []
        seen: set[str] = set()
        for key, weight in weighted_fields:
            value = research_profile.get(key, [])
            items: list[str] = []
            if isinstance(value, str):
                items = [value]
            elif isinstance(value, list):
                items = [str(item) for item in value if isinstance(item, str)]
            for item in items:
                normalized = self._normalize_phrase(item)
                if len(normalized) < 4 or normalized in seen:
                    continue
                seen.add(normalized)
                phrases.append((normalized, weight))
        return phrases

    def _normalize_phrase(self, text: str) -> str:
        lowered = text.lower()
        lowered = re.sub(r"[^a-z0-9\-\+\s]", " ", lowered)
        return " ".join(lowered.split())

    def _phrase_match_score(self, candidate: CandidatePaper) -> float:
        if not self.profile_phrases:
            return 0.0

        title_text = self._normalize_phrase(candidate.title)
        abstract_text = self._normalize_phrase(candidate.abstract)
        html_text = self._normalize_phrase(candidate.html_text[:10000])

        matched_weight = 0.0
        total_weight = 0.0
        for phrase, weight in self.profile_phrases:
            total_weight += weight
            if phrase in title_text:
                matched_weight += weight * 1.8
            elif phrase in abstract_text:
                matched_weight += weight * 1.2
            elif html_text and phrase in html_text:
                matched_weight += weight

        if total_weight <= 0.0:
            return 0.0
        return min(1.0, matched_weight / (total_weight * 1.2))

    def _matched_profile_phrases(self, candidate: CandidatePaper, *, limit: int = 3) -> list[str]:
        title_text = self._normalize_phrase(candidate.title)
        abstract_text = self._normalize_phrase(candidate.abstract)
        html_text = self._normalize_phrase(candidate.html_text[:10000])
        matched: list[tuple[float, str]] = []
        seen: set[str] = set()
        for phrase, weight in self.profile_phrases:
            if phrase in seen:
                continue
            if phrase in title_text or phrase in abstract_text or (html_text and phrase in html_text):
                matched.append((weight, phrase))
                seen.add(phrase)
        matched.sort(key=lambda item: item[0], reverse=True)
        return [phrase for _, phrase in matched[:limit]]

    def _candidate_query_text(self, candidate: CandidatePaper) -> str:
        return " ".join(
            [
                candidate.title,
                candidate.abstract,
                " ".join(candidate.categories),
                candidate.html_text[:6000],
            ]
        )

    def score_candidate(self, candidate: CandidatePaper) -> dict[str, Any]:
        query_text = self._candidate_query_text(candidate)
        query_counts = self._weighted_counts(self.text_processor.token_counts(query_text))
        scored_chunks: list[tuple[float, RagChunk]] = []
        for chunk in self.rag_index.chunks:
            score = self.text_processor.cosine_similarity(
                query_counts,
                self._weighted_counts(chunk.token_counts),
            )
            if score > 0.0:
                scored_chunks.append((score, chunk))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        top_chunks = scored_chunks[: self.top_k]
        max_score = top_chunks[0][0] if top_chunks else 0.0
        avg_score = (sum(score for score, _ in top_chunks) / len(top_chunks)) if top_chunks else 0.0
        profile_score = self.text_processor.cosine_similarity(query_counts, self.profile_counts)
        phrase_score = self._phrase_match_score(candidate)
        combined_profile_score = profile_score * 0.35 + phrase_score * 0.65
        final_score = max_score * 0.25 + avg_score * 0.1 + profile_score * 0.2 + phrase_score * 0.45

        matches = [
            {
                "score": round(score, 4),
                "source_arxiv_id": chunk.arxiv_id,
                "source_title": chunk.title,
                "snippet": chunk.text[:280],
            }
            for score, chunk in top_chunks
        ]
        return {
            "score": final_score,
            "profile_score": round(combined_profile_score, 4),
            "keyword_phrase_score": round(phrase_score, 4),
            "profile_token_score": round(profile_score, 4),
            "matched_profile_phrases": self._matched_profile_phrases(candidate),
            "matches": matches,
        }


class TodayPaperRecommender:
    def __init__(
        self,
        *,
        config: RecommendationConfig,
        profile_loader: ProfileDataLoader,
        index_store: RagIndexStore,
        inspire_client: InspireClient,
        arxiv_client: ArxivHtmlClient,
        profiler: BuildProfiler,
    ) -> None:
        self.config = config
        self.profile_loader = profile_loader
        self.index_store = index_store
        self.inspire_client = inspire_client
        self.arxiv_client = arxiv_client
        self.profiler = profiler
        self.text_processor = RagTextProcessor()

    def recommend(self, *, rebuild_rag: bool = False) -> Path | None:
        profile = self.profiler.run("load profile", self.profile_loader.load_profile)
        source_basis = profile.get("source_basis", {}) if isinstance(profile.get("source_basis"), dict) else {}
        recent_arxiv_ids = [str(item) for item in source_basis.get("recent_arxiv_ids", []) if isinstance(item, str)]
        categories = [str(item) for item in source_basis.get("categories_observed", []) if isinstance(item, str)]

        rag_index = None if rebuild_rag else self.profiler.run("load rag index", self.index_store.load_rag_index)
        if rag_index is None or not rag_index.chunks:
            builder = RagIndexBuilder(
                config=self.config,
                inspire_client=self.inspire_client,
                arxiv_client=self.arxiv_client,
                text_processor=self.text_processor,
            )
            rag_index = self.profiler.run("build rag index", lambda: builder.build(recent_arxiv_ids))
            if not rag_index.chunks:
                return None
            self.profiler.run("save rag index", lambda: self.index_store.save_rag_index(rag_index))

        candidates = self.profiler.run(
            "fetch today's arxiv papers",
            lambda: TodayArxivClient(
                max_candidates=self.config.recommend_max_candidates,
                category_limit=self.config.category_limit,
                days_back=self.config.days_back,
            ).fetch_today_candidates(categories),
        )
        if not candidates:
            payload = self._build_payload(candidates=[], ranked=[])
            output_path = self._write_outputs(payload)
            self.profiler.print_summary()
            return output_path

        retriever = RagRetriever(
            rag_index=rag_index,
            profile=profile,
            text_processor=self.text_processor,
            top_k=self.config.rag_top_k,
        )
        ranked: list[dict[str, Any]] = self.profiler.run(
            "rank candidates with rag",
            lambda: self._rank_candidates(candidates, retriever),
        )

        payload = self._build_payload(candidates=candidates, ranked=ranked)
        output_path = self._write_outputs(payload)
        self.profiler.print_summary()
        return output_path

    def _build_payload(
        self,
        *,
        candidates: list[CandidatePaper],
        ranked: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "generated_at_utc": _now_utc_iso(),
            "candidate_count": len(candidates),
            "returned_count": len(ranked),
            "recommendations": ranked,
        }

    def _write_outputs(self, payload: dict[str, Any]) -> Path:
        output_path = self.profiler.run(
            "write recommendations json",
            lambda: self.index_store.save_recommendations(payload),
        )
        self.profiler.run(
            "write recommendations summary",
            lambda: self.index_store.save_recommendations_summary(
                self._build_recommendation_summary(payload)
            ),
        )
        return output_path

    def _rank_candidates(self, candidates: list[CandidatePaper], retriever: RagRetriever) -> list[dict[str, Any]]:
        preliminary: list[tuple[CandidatePaper, dict[str, Any]]] = []
        for candidate in candidates:
            scored = retriever.score_candidate(candidate)
            score = float(scored.get("score", 0.0))
            profile_score = float(scored.get("profile_score", 0.0))
            preliminary.append((candidate, scored))

        preliminary.sort(key=lambda item: float(item[1].get("score", 0.0)), reverse=True)

        rerank_count = min(self.config.html_rerank_top_n, len(preliminary))
        for index in range(rerank_count):
            candidate, _ = preliminary[index]
            candidate.html_text = self.arxiv_client.fetch_html_text(candidate.arxiv_id)
            preliminary[index] = (candidate, retriever.score_candidate(candidate))

        ranked: list[dict[str, Any]] = []
        for candidate, scored in preliminary:
            score = float(scored.get("score", 0.0))
            profile_score = float(scored.get("profile_score", 0.0))
            if score < self.config.recommend_min_score or profile_score < self.config.recommend_min_profile_score:
                continue
            ranked.append(
                {
                    "arxiv_id": candidate.arxiv_id,
                    "title": candidate.title,
                    "abstract": candidate.abstract,
                    "categories": candidate.categories,
                    "published": candidate.published,
                    "url": candidate.url,
                    "score": round(score, 4),
                    "profile_score": round(profile_score, 4),
                    "keyword_phrase_score": scored.get("keyword_phrase_score", 0.0),
                    "profile_token_score": scored.get("profile_token_score", 0.0),
                    "matched_profile_phrases": scored.get("matched_profile_phrases", []),
                    "used_candidate_html": bool(candidate.html_text),
                    "rag_matches": scored.get("matches", []),
                }
            )
        ranked.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        if self.config.recommend_top_n <= 0:
            return ranked
        return ranked[: self.config.recommend_top_n]

    def _build_recommendation_summary(self, payload: dict[str, Any]) -> str:
        recommendations = payload.get("recommendations", [])
        candidate_count = int(payload.get("candidate_count", 0))
        returned_count = int(payload.get("returned_count", 0))
        generated_at = str(payload.get("generated_at_utc", "")).strip()
        lines = ["# Ranked Recommendations", ""]
        if generated_at:
            lines.append(f"Generated at: {generated_at}")
        lines.append(f"Candidates scanned: {candidate_count}")
        lines.append(f"Recommendations returned: {returned_count}")
        lines.append("")
        if not isinstance(recommendations, list) or not recommendations:
            if candidate_count <= 0:
                lines.append("No candidate papers were found in the current time window.")
            else:
                lines.append("No papers passed the current relevance thresholds.")
            lines.append("")
            return "\n".join(lines)

        for index, item in enumerate(recommendations, start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip()
            url = str(item.get("url", "")).strip()
            explanation = self._summarize_relevance(item)
            lines.append(f"{index}. [{title}]({url})")
            lines.append(explanation)
            lines.append("")
        return "\n".join(lines)

    def _summarize_relevance(self, item: dict[str, Any]) -> str:
        score = float(item.get("score", 0.0))
        phrases = item.get("matched_profile_phrases", [])
        phrase_text = ""
        if isinstance(phrases, list):
            cleaned = [str(phrase) for phrase in phrases[:2] if isinstance(phrase, str) and phrase]
            if cleaned:
                phrase_text = ", ".join(cleaned)

        rag_matches = item.get("rag_matches", [])
        top_source_title = ""
        if isinstance(rag_matches, list) and rag_matches and isinstance(rag_matches[0], dict):
            top_source_title = str(rag_matches[0].get("source_title", "")).strip()

        if score >= 0.24:
            level = "Strongly relevant"
        elif score >= 0.18:
            level = "Clearly relevant"
        else:
            level = "Potentially relevant"

        if phrase_text and top_source_title:
            return f"{level} because it directly matches profile topics such as {phrase_text} and is closest to your prior paper \"{top_source_title}\"."
        if phrase_text:
            return f"{level} because it directly matches profile topics such as {phrase_text}."
        if top_source_title:
            return f"{level} because it is closest in the RAG index to your prior paper \"{top_source_title}\"."
        return f"{level} based on its overlap with your profile and retrieved matches from your prior papers."


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _load_recommendation_config(config_path: Path) -> RecommendationConfig:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    profile = raw.get("profile", {}) if isinstance(raw.get("profile", {}), dict) else {}
    rag = raw.get("rag", {}) if isinstance(raw.get("rag", {}), dict) else {}
    recommend = raw.get("recommend", {}) if isinstance(raw.get("recommend", {}), dict) else {}
    paths = raw.get("paths", {}) if isinstance(raw.get("paths", {}), dict) else {}

    return RecommendationConfig(
        inspire_url=str(raw.get("inspire_url", "")).strip(),
        state_dir=Path(str(paths.get("state_dir", "state"))),
        recent_papers_n=max(1, int(profile.get("recent_papers_n", 8))),
        paper_html_max_chars=max(4000, int(profile.get("paper_html_max_chars", 18000))),
        rag_chunk_chars=max(600, int(rag.get("chunk_chars", 1800))),
        rag_chunk_overlap_chars=max(0, int(rag.get("chunk_overlap_chars", 250))),
        rag_top_k=max(1, int(rag.get("top_k", 4))),
        recommend_top_n=int(recommend.get("top_n", 0)),
        recommend_max_candidates=max(20, int(recommend.get("max_candidates", 200))),
        recommend_min_score=float(recommend.get("min_score", 0.08)),
        recommend_min_profile_score=float(recommend.get("min_profile_score", 0.09)),
        html_rerank_top_n=max(0, int(recommend.get("html_rerank_top_n", 15))),
        category_limit=max(1, int(recommend.get("category_limit", 5))),
        days_back=max(1, int(recommend.get("days_back", 1))),
    )


def recommend_today_from_config(
    config_path: Path,
    *,
    verbose: bool = False,
    rebuild_rag: bool = False,
) -> Path | None:
    config = _load_recommendation_config(config_path)
    if not config.inspire_url:
        return None

    recommender = TodayPaperRecommender(
        config=config,
        profile_loader=ProfileDataLoader(config.state_dir),
        index_store=RagIndexStore(config.state_dir),
        inspire_client=InspireClient(config.inspire_url),
        arxiv_client=ArxivHtmlClient(timeout_seconds=10, max_chars=config.paper_html_max_chars),
        profiler=BuildProfiler(enabled=verbose),
    )
    return recommender.recommend(rebuild_rag=rebuild_rag)

