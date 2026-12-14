# v5_emb_predictor_with_time

_briefing_

This package builds a public OpenAlex embedding dictionary and evaluates novelty regression on the private management submissions. Choose `openalex_tagger_v3` or `sentence_transformers` in `run.sh`; the same selected encoder processes both datasets. Labels, dates and review text are kept out of encoder inputs. The OpenAlex Torch adapter is shared under `pretrained_models/openalex_tagger_v3`; convert the downloaded model with `python -m pretrained_models.openalex_tagger_v3.convert_openalex_tagger_v3_torch` before selecting that encoder.

Run `bash models/v5_emb_predictor_with_time/run.sh` locally to build the dictionary and package for remote run. Copy the resulting `run_*` folder to the remote machine, place `subs.csv`, `sub_texts.csv` and `rev_scoresheet.csv` somewhere you feel comfortable, configure the paths in `remote_run.sh`, then run `bash models/v5_emb_predictor_with_time/remote_run.sh`.
