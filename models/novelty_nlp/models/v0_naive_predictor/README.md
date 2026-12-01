# Naive NLP novelty predictor

- Builds a dictionary from `data/novelty_nlp/openalex_dataset/works.csv`, then encodes and scores PeerRead with the frozen PyTorch OpenAlex V3 model. No training involved.
- Retrieves the top-k strictly earlier papers by cosine similarity. Familiarity is the sum of positive cosine similarities discounted by `exp(-decay_per_year * age_years)`; the novelty index is `exp(-familiarity)`. This reproduces the original naive baseline and is not calibrated to reviewer ratings. (for more scoring options, see the `SCORING_METHOD` experiment below)
- `ORIGINALITY` remains the label name and is interpreted as novelty for this experiment. Ratings never enter the encoder, dictionary or retrieval. Metrics include pooled, per-venue and original-split Pearson/Spearman correlations; no-prior-art scores are excluded from correlations.
- PeerRead has no exact submission dates. The default `venue_year_start` policy uses 1 January of the venue year as an approximate cutoff and age reference, recorded separately from `publication_date`. This excludes same-year dictionary works, but does not prove chronology relative to the actual submission. Set `require_exact` to fail instead of approximating.
- Corpus titles matching any normalised PeerRead title are excluded before indexing. This does not catch all renamed/preprint versions. Duplicate corpus IDs and missing titles are audited; missing corpus abstracts retain the encoder's missing-text behaviour. PeerRead papers missing title or abstract are recorded but not scored.
- Its fixed `Journal` document-type default matches the original baseline; `DOC_TYPE` can be changed explicitly. Venue strings pass through the original vocabulary and unknown categories use its unknown ID.

```bash
bash models/novelty_nlp/models/v0_naive_predictor/run.sh
```

PCA experiment:

```bash
bash models/novelty_nlp/models/v0_naive_predictor/experiments/novelty_correlation.sh
```

## Scoring comparison

`SCORING_METHOD` in `run.sh` selects `time_decay_sum` (default, `exp(-sum(similarity * exp(-decay * age)))`), `similarity_sum` (`exp(-sum(similarity))`), or `max_similarity` (`1 - max(similarity)`). Similarities are clipped to [0, 1]; strict date filtering and cosine top-k retrieval stay identical. No-prior-art rows retain score 1 and are excluded from correlation summaries.

```bash
bash models/novelty_nlp/models/v0_naive_predictor/experiments/scoring_comparison.sh
```
