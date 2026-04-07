# ResearchAgents

## [Overview]

`ResearchAgents` is a local research-assistant workflow for high-energy / nuclear astrophysics literature tracking.

It currently provides two object-oriented pipelines:

1. `[Profile Builder]` builds a structured research profile from an Inspire author page using recent arXiv HTML full text and Gemini.
2. `[Paper Recommender]` builds a local RAG index from your recent papers, scans recent arXiv papers in profile-aligned categories, ranks them by relevance, and writes both machine-readable and human-readable outputs.

## [Core Workflows]

### [1] Build Profile

```bash
python3 main.py --config config.json
```

This pipeline:

- resolves the Inspire author
- fetches recent literature
- reads arXiv HTML full text for your recent papers
- synthesizes a structured profile with Gemini
- saves the result to `state/profile.json`

### [2] Recommend Papers

```bash
python3 main.py --config config.json --recommend-today
```

This pipeline:

- loads `state/profile.json`
- builds or loads `state/rag_index.json`
- fetches recent arXiv papers in profile-aligned categories
- scores all fetched candidates
- reranks the strongest shortlist with candidate arXiv HTML
- writes ranked recommendations to `state/`

## [Useful Flags]

```bash
python3 main.py --config config.json --verbose
python3 main.py --config config.json --debug
python3 main.py --config config.json --recommend-today --verbose
python3 main.py --config config.json --recommend-today --rebuild-rag --verbose
```

## [Outputs]

Primary outputs:

- `state/profile.json`: structured research profile
- `state/rag_index.json`: local RAG index built from your recent own papers
- `state/today_recommendations.json`: structured ranked recommendations
- `state/today_recommendations_summary.md`: concise ranked summary with arXiv links and one-sentence relevance notes

Debug behavior:

- By default only the primary outputs are kept.
- `--debug` also saves intermediate AI artifacts during profile building.

## [Default Recommendation Behavior]

Default recommendation settings are:

- `[Time Window]` past `1` day
- `[Candidate Pool]` up to `2000` recent category-matched arXiv papers
- `[Return Mode]` all papers above threshold

You can change this in `config.json`:

- `recommend.days_back`
- `recommend.max_candidates`
- `recommend.top_n`
- `recommend.min_score`
- `recommend.min_profile_score`
- `recommend.html_rerank_top_n`

If `recommend.top_n` is set to `0`, the recommender returns all papers above threshold. If it is set to a positive integer, the results are capped to that number.

## [Configuration]

Use `config.example.json` as the template and keep your real credentials in the gitignored `config.json`.

Important sections:

- `[models]`: Gemini model selection
- `[profile]`: profile-building depth and HTML limits
- `[rag]`: chunking and retrieval settings
- `[recommend]`: paper search and ranking settings
- `[paths]`: output directory locations

## [Implementation Notes]

- arXiv HTML is used instead of PDF parsing.
- The recommender uses both profile signals and a local RAG index over your own papers.
- Profile phrases such as focus terms, systems/topics, and methods/formalisms are explicitly weighted in ranking.
- Candidate HTML is used for second-stage reranking of the strongest shortlist.

## [Project Entry Points]

- `main.py`: CLI entry point
- `profile_builder.py`: profile-building pipeline
- `paper_recommender.py`: RAG indexing and recommendation pipeline
