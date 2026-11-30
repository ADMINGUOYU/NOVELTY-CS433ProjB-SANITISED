# v0_correlation_predictor

This model measures how similar a submission is to earlier literature using OpenAlex V3 embeddings. It produces an average embedding correlation, not a calibrated novelty rating.

1. Build a reference dictionary from the six-journal OpenAlex corpus using the 1,024-dimensional `layer_norm_3` embedding.
2. Encode each submission with the same model.
3. Select all reference papers published before 1 January of the submission year, requiring at least 50 papers by default.
4. Calculate Pearson correlation across embedding coordinates between the submission and each reference paper, then average the valid correlations.

The output, `average_correlation`, ranges from -1 to 1. Higher values indicate greater embedding similarity to prior literature. Lower similarity may indicate novelty, but that interpretation needs validation against human ratings. Insufficient history or undefined correlations produce blank scores with an explanatory status.

The evaluation experiment compares this similarity score with submission-level and reviewer-level novelty ratings, reporting signed Pearson correlation and its square. Squared Pearson measures descriptive association; it is not held-out predictive R-squared. A separate PCA experiment examines associations between submission embedding axes and novelty ratings. Labels are used only for evaluation, and no mapping from similarity to novelty ratings is trained.
