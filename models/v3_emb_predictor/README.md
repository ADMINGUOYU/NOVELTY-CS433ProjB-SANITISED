# v3_emb_predictor

Builds a public embedding dictionary with SBERT or OpenAlex Tagger, then tests how similarity, time decay and optional citation measures relate to private submission novelty ratings. Includes correlations, reviewer agreement and ridge regression with manuscript-grouped cross-validation.

- Configure and run `bash models/v3_emb_predictor/run.sh` locally to build the portable bundle.
- Copy the completed bundle to the remote machine, configure its `models/v3_emb_predictor/remote_run.sh`, then launch that script for private-data analysis
