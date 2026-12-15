# Novelty NLP Models (as experiment and validation of the novelty detection approach)

> [!NOTE]
> This package uses its own conda environment and code-space. \
> **NOT** meant to be run outside this scope or to run on the remote machine.


<!-- Overview -->
## 🗺️ Overview

We use public NLP papers to explore novelty prediction before applying the approach to private management submissions. OpenAlex provides earlier literature, while PeerRead provides manuscripts and reviewer ratings for testing similarity baselines, retrieved embeddings and explicit temporal embeddings.


<!-- Setup -->
## ⚙️ Setup

> [!NOTE]
> Please run all commands below from the project root directory, with `CS433-novelty-nlp` activated.

### 🌄 Environment Setup

```bash
# Create the environment
conda env create -f models/novelty_nlp/environment.yml
# Activate before running scripts
conda activate CS433-novelty-nlp
# Remove the environment
conda env remove -n CS433-novelty-nlp
```


### 📂 Data Preparation

#### 🧩 OpenAlex Dataset

Our reference corpus covers eight NLP venues: ACL, EMNLP, NAACL-HLT, COLING, EACL, CoNLL, Computational Linguistics and TACL. Configure the API key and acquisition settings in `models/novelty_nlp/dataset/openalex_dataset/get_openalex.py`, then run:

```bash
# Download and pack to CSV
python -m models.novelty_nlp.dataset.openalex_dataset.get_openalex
python -m models.novelty_nlp.dataset.openalex_dataset.process_openalex
# Fill missing abstracts and clean the corpus
python -m models.novelty_nlp.dataset.openalex_dataset.fill_crossref
python -m models.novelty_nlp.dataset.openalex_dataset.clean_openalex
```

Outputs are under `data/novelty_nlp/openalex_dataset`. To use the final cleaned corpus, set `CORPUS="./data/novelty_nlp/openalex_dataset/works_clean.csv"` in the pipeline's bash script; the current launchers default to `works.csv`.

#### 🧩 PeerRead

```bash
python -m models.novelty_nlp.dataset.peerread.get_peerread
python -m models.novelty_nlp.dataset.peerread.process_peerread
```

The processed manuscripts are saved to `data/novelty_nlp/peerread/submissions.csv`. We use the ACL 2017 and CoNLL 2016 subsets.

> [!NOTE]
> We interpret `ORIGINALITY` as novelty for this experiment and keep the original column name. Exact submission dates are unavailable, so the default `DATE_POLICY="venue_year_start"` uses the start of the venue year as the retrieval cut-off. These are date proxies, not exact submission times.

More about the datasets: [OpenAlex](dataset/openalex_dataset/README.md) and [PeerRead](dataset/peerread/README.md). Preparation scripts preserve existing outputs; choose fresh output paths when rerunning.


#### 🧩 Encoders

For OpenAlex Tagger, download the original weights using the shared downloader, then convert them within this package:

```bash
python -m pretrained_models.openalex_tagger_v3.get_openalex_tagger_v3
# TensorFlow CPU is only needed for conversion
pip install tensorflow-cpu
python -m models.novelty_nlp.modules.openalex_tagger_v3.convert_openalex_tagger_v3
# To remove TensorFlow CPU after conversion
python -m pip uninstall tensorflow-cpu
```

Converted weights are saved under `data/novelty_nlp/openalex_tagger_v3`; subsequent pipelines use PyTorch. See the [encoder instructions](modules/openalex_tagger_v3/README.md) for conversion details.

SBERT and SPECTER2-base download their own Hugging Face weights on first use, with caches under `data/novelty_nlp/cache`. Each pipeline uses the same encoder for both the public dictionary and PeerRead manuscripts. SPECTER2-base here does not include the task adapter.


<!-- Training -->
## 🔥 Training + 📊 Evaluating

Configure the selected script, then run from the project root:

```bash
# OpenAlex similarity and time-decay baseline
bash models/novelty_nlp/models/v0_naive_predictor/run.sh
# OpenAlex embeddings: build dictionary, evaluate ridge and GRU
bash models/novelty_nlp/models/v0_naive_emb_predictor/run.sh
```

The alternative encoder pipelines also build their own dictionary and run ridge plus a recurrent network (LSTM by default):

```bash
# SBERT: sentence-transformers/all-mpnet-base-v2
bash models/novelty_nlp/models/v0_naive_emb_predictor/experiments/run_sbert.sh
# SPECTER2-base: allenai/specter2_base
bash models/novelty_nlp/models/v0_naive_emb_predictor/experiments/run_specter2.sh
```

> [!TIP]
> For temporal experiments, set `SOURCE_RUN` in `temporal_transformer.sh` to a completed OpenAlex embedding, SBERT or SPECTER2-base run. It reuses that run's embeddings, retrieved neighbours and folds; no specific run directory is fixed here.

```bash
bash models/novelty_nlp/models/v0_naive_emb_predictor/experiments/temporal_transformer.sh
```

This tests semantic-only, absolute-time, relative-time and combined-time transformers, together with shuffled-time and time-only controls. Configure `FOLDS` and `REPEATS` in the source pipeline before generating its run.

Results are saved under `results/novelty_nlp/<model name>/run_*`; standalone experiments use `results/novelty_nlp/<model name>/experiments/<experiment name>/run_*`. SBERT and SPECTER2-base use experiment names `sbert` and `specter2` respectively. All execution and results stay local.


<!-- Model packages -->
## 📦 Model Packages

| Package | What it does |
| --- | --- |
| [v0_naive_predictor](models/v0_naive_predictor) | Builds an OpenAlex embedding dictionary and scores PeerRead using similarity to earlier papers, with configurable temporal decay. Its experiments examine scoring rules, embedding correlations and query-only ridge/NN baselines. |
| [v0_naive_emb_predictor](models/v0_naive_emb_predictor) | Uses submission and retrieved-paper embeddings as inputs to ridge and recurrent regressors. Its experiments add SBERT/SPECTER2-base encoders, retrieval audits and temporal transformers. |

Standalone experiments have their own bash launchers under each package's `experiments/` directory. Set `SOURCE_RUN` where required before launching them.
