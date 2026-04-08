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
python3 email_delivery.py --dry-run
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
- `[automation]`: documented defaults for the state branch and email subject prefix used by GitHub Actions
- `[paths]`: output directory locations

## [GitHub Automation]

Two workflows are included for deployment:

- `.github/workflows/daily_recommendations.yml`: restores persisted state, bootstraps `profile.json` if needed, rebuilds recommendations daily, emails the summary, and writes updated `state/` back to the `automation-state` branch
- `.github/workflows/rebuild_profile.yml`: refreshes `state/profile.json` on a slower cadence and persists the updated state branch

Required GitHub `Secrets`:

- `INSPIRE_URL`
- `GEMINI_API_KEY`
- `RESEND_API_KEY`
- `EMAIL_FROM`
- `EMAIL_TO`

Optional GitHub `Variables`:

- `PROFILE_MODEL`
- `EMAIL_SUBJECT_PREFIX`
- `PROFILE_RECENT_PAPERS_N`
- `PROFILE_PAPER_HTML_MAX_CHARS`
- `PROFILE_FOCUS_TERMS_COUNT`
- `RAG_CHUNK_CHARS`
- `RAG_CHUNK_OVERLAP_CHARS`
- `RAG_TOP_K`
- `RECOMMEND_DAYS_BACK`
- `RECOMMEND_MAX_CANDIDATES`
- `RECOMMEND_TOP_N`
- `RECOMMEND_MIN_SCORE`
- `RECOMMEND_MIN_PROFILE_SCORE`
- `RECOMMEND_HTML_RERANK_TOP_N`
- `RECOMMEND_CATEGORY_LIMIT`
- `GEMINI_TIMEOUT_SECONDS`
- `GEMINI_MAX_RETRIES`

The workflows keep persistent outputs in a dedicated branch named `automation-state`. That branch stores the gitignored `state/` directory so scheduled runs can reuse `profile.json`, `rag_index.json`, and the latest recommendation outputs across ephemeral GitHub Actions runners.

Recommended rollout:

1. Push the `dev` branch changes and open a PR when you are happy with them.
2. Add the required GitHub secrets and any optional variables.
3. Run `Rebuild Profile` once manually to seed `state/profile.json`.
4. Run `Daily Recommendations` manually once to verify the email arrives.
5. Leave the schedule enabled for daily operation.

If no papers pass the thresholds, the workflow still succeeds and sends a short email stating that nothing relevant passed the filters that day.

## [Implementation Notes]

- arXiv HTML is used instead of PDF parsing.
- The recommender uses both profile signals and a local RAG index over your own papers.
- Profile phrases such as focus terms, systems/topics, and methods/formalisms are explicitly weighted in ranking.
- Candidate HTML is used for second-stage reranking of the strongest shortlist.
- `email_delivery.py` sends the generated summary through the Resend email API with both plain-text and HTML bodies.

## [Project Entry Points]

- `main.py`: CLI entry point
- `profile_builder.py`: profile-building pipeline
- `paper_recommender.py`: RAG indexing and recommendation pipeline
