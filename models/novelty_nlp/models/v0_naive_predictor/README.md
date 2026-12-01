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

## Query-only NN experiment

- Predicts PeerRead `ORIGINALITY` from frozen OpenAlex V3 query embeddings. Compares the training-label mean, ridge regression and a small PyTorch MLP. Retrieval and explicit time are not inputs.
- Reuses `submission_embeddings.npz` from a completed naive predictor run. IDs, labels and the source CSV fingerprint are checked. Configure `SOURCE_RUN` explicitly.
- Uses three repeats of five-fold, venue-stratified cross-validation. Identical normalised titles remain together. These folds replace PeerRead's tiny original splits and match the scoring experiment's folds with the same seed/settings. Related versions with different titles may remain undetected.
- Each fold fits centred PCA (32 components), coordinate standardisation and label standardisation on training data only. Ridge uses alpha 100; the MLP has 16 hidden ReLU units, dropout 0.2 and AdamW weight decay 0.01. It trains for 150 fixed full-batch epochs. There is no outer-test tuning or early stopping.

```bash
bash models/novelty_nlp/models/v0_naive_predictor/experiments/naive_nn_baseline.sh
```
