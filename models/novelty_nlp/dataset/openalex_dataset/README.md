# NLP OpenAlex reference corpus

Eight venues: ACL, EMNLP, NAACL-HLT, COLING, EACL, CoNLL, Computational Linguistics and TACL. Acquisition uses their configured OpenAlex primary-source IDs, includes all earlier recorded years and ends on `2016-12-31` by default. Joint proceedings and alternate source IDs are not automatically included. This is a historical reference corpus, without novelty labels; each future query must still restrict retrieval to papers strictly before its own submission date.

```bash
python -m models.novelty_nlp.dataset.openalex_dataset.get_openalex
python -m models.novelty_nlp.dataset.openalex_dataset.process_openalex
python -m models.novelty_nlp.dataset.openalex_dataset.fill_crossref
python -m models.novelty_nlp.dataset.openalex_dataset.clean_openalex
```

- `get_openalex`: writes raw JSONL and acquisition scope to `data/novelty_nlp/openalex_dataset/raw/`. Configure your OpenAlex key and email if required. Limited downloads are marked in `acquisition.json`.
- `process_openalex`: reconstructs abstracts and writes `works.csv`, keeping original metadata in `source_json`. The `journal` field contains the full journal or conference name; `venue_code` retains the short label. Malformed abstract indices remain missing and are counted.
- `fill_crossref`: fills missing abstracts by exact DOI into `works_filled.csv`, marks `abstract_source`, and caches responses in `crossref_cache.jsonl`. It never replaces existing abstracts or publication dates. It only requests records otherwise eligible for cleaning.
- `clean_openalex`: writes `works_clean.csv`, keeps English research papers with valid dates, titles and abstracts, and excludes retracted papers, paratext and explicit front matter. It removes markup and copyright boilerplate conservatively. Duplicate IDs, DOIs or exact cleaned title/abstract pairs retain the first eligible record. Unknown language is excluded and counted separately.

Every processed CSV has a `.meta.json` sidecar retaining acquisition scope and stage counts. Filling also writes `.filled.csv`; cleaning writes `.removed.csv` with exclusion reasons. Missing abstracts are never fabricated. OpenAlex dates can be approximate or differ from first online availability, so they require a separate temporal-leakage audit when joining query manuscripts. Query/preprint-version deduplication also remains necessary at retrieval time.

`OpenAlexDataset()` reads `works_clean.csv` by default and yields the preserved columns plus canonical `id`, `title`, `abstract`, `journal`, `publication_date` and `is_public` fields. The package-local `Dataset` interface provides re-iterable `batches()`. Existing outputs are not overwritten; choose fresh paths when rerunning a stage.
