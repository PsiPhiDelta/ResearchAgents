from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

INSPIREHEP_API_URL = "https://inspirehep.net/api/literature"
INSPIREHEP_AUTHORS_API_URL = "https://inspirehep.net/api/authors"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
USER_AGENT = "ResearchAgents-ProfileBuilder/1.0"


@dataclass
class ProfileConfig:
    inspire_url: str
    gemini_api_key: str
    profile_model: str
    recent_papers_n: int
    paper_html_max_chars: int
    focus_terms_count: int
    gemini_timeout_seconds: float
    gemini_max_retries: int
    save_intermediate: bool
    state_dir: Path


class BuildProfiler:
    def __init__(self, *, enabled: bool) -> None:
        self.enabled = enabled
        self._records: list[tuple[str, float]] = []

    def run(self, label: str, fn: Any) -> Any:
        started = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - started
        self._records.append((label, elapsed))
        if self.enabled:
            print(f"[verbose] {label}: {elapsed:.2f}s")
        return result

    def print_summary(self) -> None:
        if not self.enabled or not self._records:
            return
        total = sum(seconds for _, seconds in self._records)
        print("[verbose] timing summary:")
        for label, seconds in sorted(self._records, key=lambda item: item[1], reverse=True):
            share = (seconds / total * 100.0) if total else 0.0
            print(f"[verbose]   {label}: {seconds:.2f}s ({share:.1f}%)")
        print(f"[verbose]   total: {total:.2f}s")


@dataclass
class PaperRecord:
    arxiv_id: str
    title: str
    abstract: str
    html_text: str
    categories: list[str]
    published: str
    inspire_url: str = ""


@dataclass
class Identity:
    display_name: str
    inspire_author_id: str
    inspire_url: str


@dataclass
class ResearchProfile:
    focus_summary: str
    focus_terms: list[str]
    research_questions: list[str]
    methods_formalisms: list[str]
    systems_topics: list[str]
    non_focus_areas: list[str]


@dataclass
class SourceBasis:
    recent_arxiv_ids: list[str]
    categories_observed: list[str]
    generated_at_utc: str
    papers_used: int


@dataclass
class QualityReport:
    validation_flags: list[str]
    confidence_notes: list[str]
    refinement_pass_count: int


@dataclass
class FinalProfile:
    identity: Identity
    research_profile: ResearchProfile
    source_basis: SourceBasis
    quality: QualityReport


def _safe_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_url_text(url: str, *, timeout_seconds: float) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=float(timeout_seconds)) as response:
        return response.read().decode("utf-8", "ignore")


def _read_url_json(url: str, *, timeout_seconds: float) -> dict[str, Any]:
    return json.loads(_read_url_text(url, timeout_seconds=timeout_seconds))


def _strip_html_to_text(html: str, *, max_chars: int) -> str:
    value = html or ""
    value = re.sub(r"(?is)<(script|style)[^>]*>.*?</\\1>", " ", value)
    value = re.sub(r"(?s)<[^>]+>", " ", value)
    value = (
        value.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    value = " ".join(value.split())
    return value[: max(0, int(max_chars))]


def _extract_json_object(text: str) -> dict[str, Any] | None:
    value = (text or "").strip()
    if not value:
        return None

    if value.startswith("{") and value.endswith("}"):
        try:
            data = json.loads(value)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            pass

    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)

    start = value.find("{")
    if start < 0:
        return None

    depth = 0
    in_str = False
    esc = False
    for index in range(start, len(value)):
        ch = value[index]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    data = json.loads(value[start : index + 1])
                    return data if isinstance(data, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def _extract_model_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates", [])
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    out: list[str] = []
    for part in parts:
        text = _safe_text(part.get("text", ""))
        if text:
            out.append(text)
    return " ".join(out)


class InspireClient:
    def __init__(self, inspire_url: str, timeout_seconds: float = 25) -> None:
        self.inspire_url = _safe_text(inspire_url)
        self.timeout_seconds = timeout_seconds

    def resolve_author_id(self) -> str:
        parsed = urlparse(self.inspire_url)
        segments = [segment for segment in parsed.path.split("/") if segment]
        for index, segment in enumerate(segments):
            if segment == "authors" and index + 1 < len(segments):
                candidate = segments[index + 1]
                if candidate.isdigit():
                    return candidate
        return ""

    def fetch_author_record(self, author_id: str) -> dict[str, Any]:
        return _read_url_json(
            f"{INSPIREHEP_AUTHORS_API_URL}/{author_id}",
            timeout_seconds=self.timeout_seconds,
        )

    def fetch_recent_literature(self, author_id: str, size: int) -> list[dict[str, Any]]:
        params = {"q": f"authors.recid:{author_id}", "size": int(size), "sort": "mostrecent"}
        url = f"{INSPIREHEP_API_URL}?{urlencode(params)}"
        payload = _read_url_json(url, timeout_seconds=self.timeout_seconds)
        return payload.get("hits", {}).get("hits", []) or []

    def extract_recent_arxiv_ids(self, hits: list[dict[str, Any]], limit: int) -> list[str]:
        out: list[str] = []
        for hit in hits:
            metadata = hit.get("metadata", {}) if isinstance(hit.get("metadata", {}), dict) else {}
            eprints = metadata.get("arxiv_eprints", [])
            if isinstance(eprints, list) and eprints:
                arxiv_id = _safe_text(eprints[0].get("value", ""))
                if arxiv_id:
                    out.append(arxiv_id)
            if len(out) >= int(limit):
                break

        seen: set[str] = set()
        deduped: list[str] = []
        for arxiv_id in out:
            if arxiv_id in seen:
                continue
            seen.add(arxiv_id)
            deduped.append(arxiv_id)
        return deduped

    def build_identity(self, author_record: dict[str, Any], author_id: str) -> Identity:
        metadata = author_record.get("metadata", {}) if isinstance(author_record.get("metadata", {}), dict) else {}
        name_info = metadata.get("name", {}) if isinstance(metadata.get("name", {}), dict) else {}
        display_name = _safe_text(name_info.get("preferred_name", "")) or _safe_text(
            name_info.get("value", "")
        )
        if not display_name:
            display_name = f"Inspire Author {author_id}"
        return Identity(display_name=display_name, inspire_author_id=author_id, inspire_url=self.inspire_url)

    def extract_categories(self, author_record: dict[str, Any], hits: list[dict[str, Any]]) -> list[str]:
        categories: list[str] = []
        metadata = author_record.get("metadata", {}) if isinstance(author_record.get("metadata", {}), dict) else {}
        raw_categories = metadata.get("arxiv_categories", [])
        if isinstance(raw_categories, list):
            for item in raw_categories:
                cat = _safe_text(item)
                if cat:
                    categories.append(cat)

        for hit in hits:
            md = hit.get("metadata", {}) if isinstance(hit.get("metadata", {}), dict) else {}
            raw_categories = md.get("arxiv_categories", [])
            if isinstance(raw_categories, list):
                for item in raw_categories:
                    cat = _safe_text(item)
                    if cat:
                        categories.append(cat)
            eprints = md.get("arxiv_eprints", [])
            if isinstance(eprints, list):
                for eprint in eprints:
                    eprint_categories = eprint.get("categories", []) if isinstance(eprint, dict) else []
                    if isinstance(eprint_categories, list):
                        for item in eprint_categories:
                            cat = _safe_text(item)
                            if cat:
                                categories.append(cat)

        seen: set[str] = set()
        deduped: list[str] = []
        for cat in categories:
            if cat in seen:
                continue
            seen.add(cat)
            deduped.append(cat)
        return deduped


class ArxivHtmlClient:
    def __init__(self, *, timeout_seconds: float, max_chars: int) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_chars = max_chars

    def fetch_html_text(self, arxiv_id: str) -> str:
        try:
            html = _read_url_text(
                f"https://arxiv.org/html/{arxiv_id}",
                timeout_seconds=self.timeout_seconds,
            )
        except (HTTPError, URLError, TimeoutError, ValueError):
            return ""
        return _strip_html_to_text(html, max_chars=self.max_chars)


class GeminiProfileSynthesizer:
    def __init__(self, *, api_key: str, model: str, timeout_seconds: float, max_retries: int) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def _post_json(self, prompt: str, *, max_output_tokens: int) -> dict[str, Any] | None:
        endpoint = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": max(3072, int(max_output_tokens)),
                "responseMimeType": "application/json",
            },
        }

        delay = 1.0
        for attempt in range(max(1, int(self.max_retries))):
            request = Request(
                endpoint,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": USER_AGENT,
                    "X-goog-api-key": self.api_key,
                },
                data=json.dumps(body).encode("utf-8"),
                method="POST",
            )
            try:
                with urlopen(request, timeout=float(self.timeout_seconds)) as response:
                    return json.loads(response.read().decode("utf-8", "ignore"))
            except HTTPError as exc:
                if exc.code in (429, 503) and attempt < self.max_retries - 1:
                    time.sleep(delay)
                    delay = min(8.0, delay * 2.0)
                    continue
                return None
            except (URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
                if attempt < self.max_retries - 1:
                    time.sleep(delay)
                    delay = min(8.0, delay * 2.0)
                    continue
                return None
        return None

    def _run_json_pass(self, prompt: str, *, max_output_tokens: int) -> dict[str, Any] | None:
        payload = self._post_json(prompt, max_output_tokens=max_output_tokens)
        if not payload:
            return None
        return _extract_json_object(_extract_model_text(payload))

    def _compact_evidence(self, evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compact: list[dict[str, Any]] = []
        for item in evidence:
            compact.append(
                {
                    "arxiv_id": item.get("arxiv_id", ""),
                    "title": item.get("title", ""),
                    "paper_summary": _safe_text(item.get("paper_summary", ""))[:400],
                    "topics": (item.get("topics", []) or [])[:8],
                    "methods_formalisms": (item.get("methods_formalisms", []) or [])[:6],
                    "systems_topics": (item.get("systems_topics", []) or [])[:6],
                    "notable_phrases": (item.get("notable_phrases", []) or [])[:6],
                }
            )
        return compact

    def build_paper_evidence(self, papers: list[PaperRecord]) -> list[dict[str, Any]]:
        evidence: list[dict[str, Any]] = []
        for paper in papers:
            prompt = (
                "You are analyzing one research paper for profile building.\n"
                "Return ONLY valid JSON with keys:\n"
                "- paper_summary\n"
                "- topics\n"
                "- methods_formalisms\n"
                "- systems_topics\n"
                "- notable_phrases\n\n"
                "Rules:\n"
                "- Use domain phrases, not affiliations or addresses\n"
                "- Avoid LaTeX/math rendering garbage\n"
                "- Base the output on the paper content\n\n"
                f"Title: {paper.title}\n"
                f"Categories: {paper.categories}\n"
                f"Abstract: {paper.abstract}\n"
                f"HTML full text: {paper.html_text[:5000]}\n"
            )
            data = self._run_json_pass(prompt, max_output_tokens=450)
            if data:
                data["arxiv_id"] = paper.arxiv_id
                data["title"] = paper.title
                evidence.append(data)
        return evidence

    def synthesize_profile(
        self,
        *,
        identity: Identity,
        categories: list[str],
        evidence: list[dict[str, Any]],
        focus_terms_count: int,
    ) -> dict[str, Any] | None:
        compact_evidence = self._compact_evidence(evidence)
        prompt = (
            "You are synthesizing a research profile from multiple paper-level evidence objects.\n"
            "Return ONLY valid JSON with keys:\n"
            "- focus_summary\n"
            "- focus_terms\n"
            "- research_questions\n"
            "- methods_formalisms\n"
            "- systems_topics\n"
            "- non_focus_areas\n"
            "- arxiv_categories\n\n"
            f"Rules:\n- focus_terms should contain about {focus_terms_count} high-signal domain phrases\n"
            "- Prefer phrases over generic single words\n"
            "- Avoid authors, affiliations, addresses, and formatting artifacts\n\n"
            f"Researcher: {identity.display_name}\n"
            f"Observed arXiv categories: {categories}\n"
            f"Paper evidence objects: {json.dumps(compact_evidence, ensure_ascii=True)}\n"
        )
        profile = self._run_json_pass(prompt, max_output_tokens=700)
        if profile:
            return profile

        if len(compact_evidence) <= 4:
            return None

        fallback_prompt = (
            "You are synthesizing a research profile from the strongest recent paper evidence.\n"
            "Return ONLY valid JSON with keys:\n"
            "- focus_summary\n"
            "- focus_terms\n"
            "- research_questions\n"
            "- methods_formalisms\n"
            "- systems_topics\n"
            "- non_focus_areas\n"
            "- arxiv_categories\n\n"
            f"Researcher: {identity.display_name}\n"
            f"Observed arXiv categories: {categories}\n"
            f"Paper evidence objects: {json.dumps(compact_evidence[:4], ensure_ascii=True)}\n"
        )
        return self._run_json_pass(fallback_prompt, max_output_tokens=700)

    def critique_profile(self, candidate_profile: dict[str, Any]) -> dict[str, Any] | None:
        prompt = (
            "You are reviewing a draft research profile for noise and missing important themes.\n"
            "Return ONLY valid JSON with keys:\n"
            "- issues\n"
            "- missing_themes\n"
            "- noisy_terms\n"
            "- suggested_fixes\n\n"
            f"Draft profile: {json.dumps(candidate_profile, ensure_ascii=True)}\n"
        )
        return self._run_json_pass(prompt, max_output_tokens=500)

    def finalize_profile(
        self,
        *,
        candidate_profile: dict[str, Any],
        critique: dict[str, Any] | None,
        focus_terms_count: int,
    ) -> dict[str, Any] | None:
        prompt = (
            "You are producing the final normalized research profile.\n"
            "Return ONLY valid JSON with keys:\n"
            "- focus_summary\n"
            "- focus_terms\n"
            "- research_questions\n"
            "- methods_formalisms\n"
            "- systems_topics\n"
            "- non_focus_areas\n"
            "- arxiv_categories\n"
            "- confidence_notes\n\n"
            f"Rules:\n- focus_terms must contain at most {focus_terms_count} items\n"
            "- Remove affiliations, addresses, author names, generic words, and formatting noise\n"
            "- Prefer canonical multi-word phrases where possible\n\n"
            f"Candidate profile: {json.dumps(candidate_profile, ensure_ascii=True)}\n"
            f"Critique: {json.dumps(critique or {}, ensure_ascii=True)}\n"
        )
        return self._run_json_pass(prompt, max_output_tokens=800) or candidate_profile


class ProfileValidator:
    def _coerce_list(self, values: Any, *, limit: int) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            return out
        for raw in values:
            value = _safe_text(str(raw))
            if not value:
                continue
            low = value.lower()
            if low in seen:
                continue
            seen.add(low)
            out.append(value)
            if len(out) >= limit:
                break
        return out

    def _clean_categories(self, values: Any) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        if not isinstance(values, list):
            return out
        for raw in values:
            value = _safe_text(raw)
            if not value:
                continue
            if not re.fullmatch(r"[a-z\-]+(\.[A-Z]{2})?", value):
                continue
            if value in seen:
                continue
            seen.add(value)
            out.append(value)
        return out[:20]

    def validate(
        self,
        *,
        identity: Identity,
        raw_profile: dict[str, Any],
        source_categories: list[str],
        refinement_pass_count: int,
    ) -> FinalProfile:
        focus_terms = self._coerce_list(raw_profile.get("focus_terms", []), limit=20)
        methods = self._coerce_list(raw_profile.get("methods_formalisms", []), limit=12)
        systems = self._coerce_list(raw_profile.get("systems_topics", []), limit=12)
        questions = self._coerce_list(raw_profile.get("research_questions", []), limit=12)
        exclusions = self._coerce_list(raw_profile.get("non_focus_areas", []), limit=10)

        categories = self._clean_categories(raw_profile.get("arxiv_categories", []))
        if not categories:
            categories = self._clean_categories(source_categories)

        focus_summary = _safe_text(str(raw_profile.get("focus_summary", "")))
        if len(focus_summary) > 900:
            sentence_end = focus_summary.rfind(".", 0, 900)
            focus_summary = focus_summary[: sentence_end + 1] if sentence_end > 300 else focus_summary[:900]
        if not focus_summary:
            focus_summary = "AI-generated research profile based on recent arXiv HTML full text."

        confidence_notes = self._coerce_list(raw_profile.get("confidence_notes", []), limit=8)
        if not confidence_notes:
            confidence_notes = [
                "Built from recent Inspire papers using arXiv HTML full text and three AI refinement passes."
            ]

        validation_flags: list[str] = []
        if len(focus_terms) < 8:
            validation_flags.append("low_focus_term_count")
        if not categories:
            validation_flags.append("missing_categories")
        if not methods:
            validation_flags.append("missing_methods")
        if not systems:
            validation_flags.append("missing_systems_topics")

        return FinalProfile(
            identity=identity,
            research_profile=ResearchProfile(
                focus_summary=focus_summary,
                focus_terms=focus_terms,
                research_questions=questions,
                methods_formalisms=methods,
                systems_topics=systems,
                non_focus_areas=exclusions,
            ),
            source_basis=SourceBasis(
                recent_arxiv_ids=[],
                categories_observed=categories,
                generated_at_utc=_now_utc_iso(),
                papers_used=0,
            ),
            quality=QualityReport(
                validation_flags=validation_flags,
                confidence_notes=confidence_notes,
                refinement_pass_count=refinement_pass_count,
            ),
        )


class ProfileStore:
    def __init__(self, state_dir: Path, *, save_intermediate: bool) -> None:
        self.state_dir = state_dir
        self.save_intermediate = save_intermediate
        self._intermediate_names = (
            "paper_evidence.json",
            "candidate_profile.json",
            "profile_critique.json",
            "final_profile_raw.json",
        )

    def clear_intermediate_files(self) -> None:
        for name in self._intermediate_names:
            path = self.state_dir / name
            if path.exists():
                path.unlink()

    def save_profile(self, profile: FinalProfile) -> Path:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self.state_dir / "profile.json"
        path.write_text(json.dumps(asdict(profile), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def save_intermediate_json(self, name: str, payload: Any) -> None:
        if not self.save_intermediate:
            return
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


class ProfileBuilder:
    def __init__(
        self,
        *,
        config: ProfileConfig,
        inspire_client: InspireClient,
        arxiv_client: ArxivHtmlClient,
        synthesizer: GeminiProfileSynthesizer,
        store: ProfileStore,
        profiler: BuildProfiler,
    ) -> None:
        self.config = config
        self.inspire_client = inspire_client
        self.arxiv_client = arxiv_client
        self.synthesizer = synthesizer
        self.store = store
        self.profiler = profiler

    def build(self) -> Path | None:
        if not self.store.save_intermediate:
            self.store.clear_intermediate_files()

        author_id = self.profiler.run("resolve author id", self.inspire_client.resolve_author_id)
        if not author_id:
            return None

        author_record = self.profiler.run(
            "fetch author record",
            lambda: self.inspire_client.fetch_author_record(author_id),
        )
        hits = self.profiler.run(
            "fetch recent literature",
            lambda: self.inspire_client.fetch_recent_literature(
                author_id, size=max(40, self.config.recent_papers_n * 3)
            ),
        )
        identity = self.profiler.run(
            "build identity",
            lambda: self.inspire_client.build_identity(author_record, author_id),
        )
        observed_categories = self.profiler.run(
            "extract categories",
            lambda: self.inspire_client.extract_categories(author_record, hits),
        )
        recent_arxiv_ids = self.profiler.run(
            "extract recent arxiv ids",
            lambda: self.inspire_client.extract_recent_arxiv_ids(hits, self.config.recent_papers_n),
        )

        papers: list[PaperRecord] = []
        def collect_recent_papers() -> list[PaperRecord]:
            collected: list[PaperRecord] = []
            for hit in hits:
                metadata = hit.get("metadata", {}) if isinstance(hit.get("metadata", {}), dict) else {}
                eprints = metadata.get("arxiv_eprints", [])
                arxiv_id = ""
                if isinstance(eprints, list) and eprints:
                    arxiv_id = _safe_text(eprints[0].get("value", ""))
                if not arxiv_id or arxiv_id not in recent_arxiv_ids:
                    continue

                titles = metadata.get("titles", [])
                title = _safe_text(titles[0].get("title", "")) if isinstance(titles, list) and titles else ""
                abstracts = metadata.get("abstracts", [])
                abstract = _safe_text(abstracts[0].get("value", "")) if isinstance(abstracts, list) and abstracts else ""

                categories: list[str] = []
                if isinstance(eprints, list) and eprints and isinstance(eprints[0], dict):
                    eprint_categories = eprints[0].get("categories", [])
                    if isinstance(eprint_categories, list):
                        for item in eprint_categories:
                            cat = _safe_text(item)
                            if cat:
                                categories.append(cat)
                if not categories:
                    raw_categories = metadata.get("arxiv_categories", [])
                    if isinstance(raw_categories, list):
                        for item in raw_categories:
                            cat = _safe_text(item)
                            if cat:
                                categories.append(cat)

                html_text = self.arxiv_client.fetch_html_text(arxiv_id)
                if not html_text:
                    continue

                control_number = metadata.get("control_number")
                collected.append(
                    PaperRecord(
                        arxiv_id=arxiv_id,
                        title=title or f"arXiv:{arxiv_id}",
                        abstract=abstract,
                        html_text=html_text,
                        categories=categories,
                        published=str(metadata.get("preprint_date", "") or metadata.get("earliest_date", "") or ""),
                        inspire_url=f"https://inspirehep.net/literature/{control_number}" if control_number else "",
                    )
                )
            return collected

        papers = self.profiler.run("fetch and clean arxiv html", collect_recent_papers)

        if not papers:
            return None

        paper_evidence = self.profiler.run(
            "gemini evidence extraction",
            lambda: self.synthesizer.build_paper_evidence(papers),
        )
        if not paper_evidence:
            return None
        self.store.save_intermediate_json("paper_evidence.json", paper_evidence)

        candidate_profile = self.profiler.run(
            "gemini cross-paper synthesis",
            lambda: self.synthesizer.synthesize_profile(
                identity=identity,
                categories=observed_categories,
                evidence=paper_evidence,
                focus_terms_count=self.config.focus_terms_count,
            ),
        )
        if not candidate_profile:
            return None
        self.store.save_intermediate_json("candidate_profile.json", candidate_profile)

        critique = self.profiler.run(
            "gemini critique",
            lambda: self.synthesizer.critique_profile(candidate_profile),
        )
        self.store.save_intermediate_json("profile_critique.json", critique or {})

        final_raw = self.profiler.run(
            "gemini final normalization",
            lambda: self.synthesizer.finalize_profile(
                candidate_profile=candidate_profile,
                critique=critique,
                focus_terms_count=self.config.focus_terms_count,
            ),
        )
        if not final_raw:
            return None
        self.store.save_intermediate_json("final_profile_raw.json", final_raw)

        validator = ProfileValidator()
        final_profile = self.profiler.run(
            "structural validation",
            lambda: validator.validate(
                identity=identity,
                raw_profile=final_raw,
                source_categories=observed_categories,
                refinement_pass_count=3,
            ),
        )
        final_profile.source_basis.recent_arxiv_ids = recent_arxiv_ids
        final_profile.source_basis.categories_observed = observed_categories
        final_profile.source_basis.papers_used = len(papers)

        profile_path = self.profiler.run(
            "write profile json",
            lambda: self.store.save_profile(final_profile),
        )
        self.profiler.print_summary()
        return profile_path


def _load_config(config_path: Path) -> ProfileConfig:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    models = raw.get("models", {}) if isinstance(raw.get("models", {}), dict) else {}
    profile = raw.get("profile", {}) if isinstance(raw.get("profile", {}), dict) else {}
    gemini = raw.get("gemini", {}) if isinstance(raw.get("gemini", {}), dict) else {}
    debug = raw.get("debug", {}) if isinstance(raw.get("debug", {}), dict) else {}
    paths = raw.get("paths", {}) if isinstance(raw.get("paths", {}), dict) else {}

    return ProfileConfig(
        inspire_url=_safe_text(raw.get("inspire_url", "")),
        gemini_api_key=_safe_text(raw.get("gemini_api_key", "")),
        profile_model=_safe_text(models.get("profile", "gemini-2.5-pro")) or "gemini-2.5-pro",
        recent_papers_n=max(1, int(profile.get("recent_papers_n", 8))),
        paper_html_max_chars=max(4000, int(profile.get("paper_html_max_chars", 18000))),
        focus_terms_count=max(10, int(profile.get("focus_terms_count", 20))),
        gemini_timeout_seconds=float(gemini.get("timeout_seconds", 30)),
        gemini_max_retries=max(1, int(gemini.get("max_retries", 4))),
        save_intermediate=bool(debug.get("save_intermediate", True)),
        state_dir=Path(str(paths.get("state_dir", "state"))),
    )


def build_profile_from_config(
    config_path: Path,
    *,
    verbose: bool = False,
    save_intermediate: bool | None = None,
) -> Path | None:
    cfg = _load_config(config_path)
    if not cfg.inspire_url or not cfg.gemini_api_key:
        return None
    if save_intermediate is not None:
        cfg.save_intermediate = save_intermediate

    builder = ProfileBuilder(
        config=cfg,
        inspire_client=InspireClient(cfg.inspire_url),
        arxiv_client=ArxivHtmlClient(timeout_seconds=10, max_chars=cfg.paper_html_max_chars),
        synthesizer=GeminiProfileSynthesizer(
            api_key=cfg.gemini_api_key,
            model=cfg.profile_model,
            timeout_seconds=cfg.gemini_timeout_seconds,
            max_retries=cfg.gemini_max_retries,
        ),
        store=ProfileStore(cfg.state_dir, save_intermediate=cfg.save_intermediate),
        profiler=BuildProfiler(enabled=verbose),
    )
    return builder.build()

