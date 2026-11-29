# v0_naive_predictor

_Just a demonstration network (for model setup and remote execution)_

## Prepare

Run from the project root on Linux with Python 3.10-3.13 and venv support. First acquire the public corpus and convert the tagger weights; see [OpenAlex tagger V3](../../pretrained_models/openalex_tagger_v3/README.md).

```bash
PYTHON=python3 bash models/v0_naive_predictor/run.sh --corpus data/openalex_dataset/works.csv
```

Converted assets default to `data/openalex_tagger_v3/converted/`; override with `--encoder-assets PATH`. The actual tagger conversion still needs implementation and verification before this pipeline can run with real embeddings.

## Remote execution

Copy the entire completed `results/v0_naive_predictor/local/run_*/` folder, then run inside it:

```bash
PYTHON=python3 bash models/v0_naive_predictor/remote_run.sh --submissions /private/subs.csv --texts /private/sub_texts.csv
```

Set `PYTHON=python` or a full executable path if needed. The launcher creates `.venv` and installs offline from `wheelhouse/`. Wheels must match the destination CPU and Python version. For a different target, use the local pipeline's `--target-platform`, `--target-python-version`, `--target-implementation` and `--target-abi` options. Use `--wheelhouse PATH` to build from existing wheels.

The bundle preserves repository paths. Private submissions are read locally and never added to the public database. The default memory cap is 2 GiB; the actual tagger still needs measurement under this limit.

## Score and results

Retrieve the top-k cosine neighbours published strictly before the submission date, excluding the query ID. Return evidence in chronological order and calculate:

`exp(-sum(max(0, cosine_i) * exp(-decay_per_year * age_years_i)))`

Defaults: k = 20, decay = 0.1/year, age = elapsed days / 365. No prior art gives 1. This is an uncalibrated novelty index; `scoreNovelty` labels are used only for descriptive Pearson correlation after prediction.

Each remote run saves `predictions.csv`, `neighbours.jsonl`, `metrics.json` and configuration under `results/v0_naive_predictor/remote/`. `COMPLETE.json` marks success.

## Checks

```bash
python -m unittest -v utility.remote_checker.test_core models.v0_naive_predictor.tests.test_core
OPENBLAS_NUM_THREADS=1 python -m utility.remote_checker.check_memory
python -m models.v0_naive_predictor.tests.check_bundle --bundle results/v0_naive_predictor/local/run_<id>
```

The bundle check uses the supplied synthetic submission CSVs to verify offline relocation, date filtering and agreement with direct API predictions. It requires a completed OpenAlex bundle.
