# NOVELTY-CS433ProjB
Novelty (Expert) system (EPFL CS-433 Project B) \
_Data / Code sanitised version (for public release)_

<!-- Overview -->
## 🗺️ Overview

We explore paper novelty prediction by comparing submissions with earlier literature from six management journals on OpenAlex. We test embedding similarity baselines and learned models with explicit temporal embeddings against human novelty ratings.


<!-- Setup -->
## ⚙️ Setup

> [!NOTE]
> Please run all commands below from the project root directory. \
> i.e. `<NOVELTY-CS433ProjB>/`

<!-- Instructions for setting up the environment -->
### 🌄 Environment Setup

> [!TIP]
> The environment requirements for this project is SCATTERED (as we consider local and remote execution; different experiment/model setups; different datasources and pre-trained models; etc.).\
> Good thing to know is that we provide `requirements.txt` everywhere that some requirements are needed. (`requirements.txt` at root contains only `numpy` as a base requirement).\
> You are also going to see `.../requirements_conversion.txt` as additional requirements to use some features (read the `README.md` in such package for more details).\

In general, we use `.venv` instead of `conda` for most part of this project. We have written a helper script at `./utility/environment_helper.sh` to help you configure the environment, command line format:

```bash
# Create environment & Install requirements
bash utility/environment_helper.sh install <path/to/requirement.txt>
# To check if the environment is correctly set up
bash utility/environment_helper.sh check
# To remove the environment
bash utility/environment_helper.sh remove
```

Alternatively, you can configure parts manually (`./utility/environment_helper.sh`) and install with `bash utility/environment_helper.sh`

```bash
ACTION="${1:-check}"  # install | check | remove
REQUIREMENTS="${2:-$ROOT/requirements.txt}"  # path to requirements file
```

> [!TIP]
> Our packages under `./models` have `run.sh` and `remote_run.sh`, these scripts are pre-configured to install the package requirements and run the pipelines, but you can comment-out that before running the bash script.

> [!NOTE]
> All our <span style="font-variant: small-caps;">Novelty</span> experiments/models are named under `./models/v<x>_<name>` (`v<x>` stands version number) \
> `./models/novelty_nlp` holds our exploratory/widening experiments on NLP contexts. As this NLP setup is fully local experiments (no remote-side pipelines), we used a `conda` environment for the entire package \
> `./models/ML` is obsolete and not used, if interested, it only requires `numpy` as the base requirement


<!-- Data preparation -->
### 📂 Data Preparation

> [!IMPORTANT]
> Here, we only guide through the scripts to run to set all required stuff up, please check the requirements of a specific script before running it (within the package/directory's requirements' file, of that script) \
> We know this is not ideal, but ... tender us ;-)

> [!TIP]
> All downloads and processing are defaulted to be done in `./data`


<!-- OpenAlex Dataset -->
#### 🧩 OpenAlex Dataset

This is the knowledge-base we have chosen for our novelty prediction, 6 selected management journals from OpenAlex. The directory you should focus on is `./dataset/openalex_dataset`

> [!IMPORTANT]
> You need a valid OpenAlex API key to download the dataset, simply register with your email (only) and request your API key here: [OpenAlex API Key](https://openalex.org/settings/api)

To download the dataset, configure your OpenAlex API key in `./dataset/openalex_dataset/get_openalex.py`, then run:

```bash
python -m dataset.openalex_dataset.get_openalex
```

After the download, we might want to pre-process and clean the dataset we got (you do not need to change the setups if you followed the default download location setup):

```bash
# General pre-process (pack to csv)
python -m dataset.openalex_dataset.process_openalex
# Fill missing Crossref
python -m dataset.openalex_dataset.fill_crossref
# Dataset Cleansing
python -m dataset.openalex_dataset.clean_openalex
```

> [!NOTE]
> If you want to run the NLP package, you should get the NLP focused OpenAlex dataset at `./models/novelty_nlp/dataset/openalex_dataset` (similar command) \
> PLUS, you will need the PeerRead dataset, follow code in `./models/novelty_nlp/dataset/peerread`


<!-- OpenAlex Tagger V3 -->
#### 🧩 OpenAlex Tagger V3

OpenAlex Tagger V3 is initially used to generate paper topics (tags), we use this model and extract intermediate features to encode our papers. For the Sentence-BERT comparison, it uses transformer pipeline, so no need to download the model ourselves.

> [!TIP]
> OpenAlex Tagger V3 initially in Tensorflow format, but some of our code use ported version (some in numpy compute graph and some in PyTorch), depending on which package you want to run, you might need to install additional requirements for the conversion. But in general, you should install Tensorflow, cpu package is enough for conversion. \
> **Experiment package and port used**: \
> - `models/v0_naive_predictor`: local (Tensorflow) / remote (numpy) \
> - `models/v0_correlation_predictor`: local (Tensorflow) / remote (numpy) \
> - `models/v3_emb_predictor`: local (PyTorch) / remote (PyTorch) \
> - `models/v5_emb_predictor_with_time`: local (PyTorch) / remote (PyTorch) \

> [!IMPORTANT]
> You need to install extra requirements before running the scripts below

The directory you should focus is `./pretrained_models/openalex_tagger_v3`, run the command below:

```bash
# Download the model
python -m pretrained_models.openalex_tagger_v3.get_openalex_tagger_v3
# Convert to numpy compute graph
python -m pretrained_models.openalex_tagger_v3.convert_openalex_tagger_v3
# Convert to PyTorch compatible model
python -m pretrained_models.openalex_tagger_v3.convert_openalex_tagger_v3_torch
```

> [!NOTE]
> If you want to run the NLP package, you should run the conversion script here (only conversion for downloading use the script mentioned above): `./models/novelty_nlp/modules/openalex_tagger_v3`


<!-- Training -->
## 🔥 Training + 📊 Evaluating

> [!TIP]
> For our <span style="font-variant: small-caps;">Novelty</span> experiments, as they are run/evaluated on the remote (where the un-publish dataset is only available), we divided our pipeline into two parts: local and remote. \
> The local part is to prepare the data and features, and the remote part is to train and evaluate the model. \
> The locals, namely `pipeline.py` and `run.sh` pair under each package; and The remotes, namely `remote_pipeline.py` and `remote_run.sh` pair under each package. \
> Our local pipeline will help packing all required data/features/code inside the run result's artifacts (results under `./results/<model name>/local/run_<timestamp>`). The run artifacts is actually a mini-repo (similar structure to the current repo but only contains required files). The `./results/<model name>/local/run_<timestamp>` folder is meant to be copied to the remote and run directly. \
> More about pipeline packing? Refer to `./utility/packer.py` or any of the `pipeline.py` script under each package.

> [!IMPORTANT]
> As the remote dataset is unavailable, one might not be able to actually run the remote pipeline, but you can still run the local pipeline to prepare the data/features and pack the artifacts. \
> Or if one wants to experiment the whole experiment, one can refer to the NLP package, which is fully local and can be run without any remote dataset. (consult the `README.md` in `./models/novelty_nlp` for more details)

To run the local pipeline (take `models/v0_naive_predictor` as an example). Configure the parameters and settings in `models/v0_naive_predictor/run.sh` and run:

```bash
bash models/v0_naive_predictor/run.sh
```

The run will generate a `./results/v0_naive_predictor/local/run_<timestamp>` folder, which contains all the artifacts for the remote pipeline. Copy the folder to remote, configure `run_<timestamp>/models/v0_naive_predictor/remote_run.sh` (`SUBMISSIONS`, `TEXTS` to the private dataset's csv files, if available), and run:

```bash
# change directory (if you have not done so)
cd path/to/run_<timestamp>
# run the remote pipeline (contains automatically environment setup and requirements installation, OR you can do it manually)
bash models/v0_naive_predictor/remote_run.sh
```

> [!NOTE]
> The private dataset also includes reviews (`rev_scoresheet.csv`). `models/v3_emb_predictor` and `models/v5_emb_predictor_with_time` require this file; configure `REVIEWS` in their `remote_run.sh` alongside `SUBMISSIONS` and `TEXTS`.

The results will be saved in `./results/v0_naive_predictor/remote/run_<timestamp>` folder.

Optionally, if a model package has `experiments` directory, you can run those on their targeted machine (local or remote). They have their own run scripts (bash) and will generate results under `./results/<model name>/experiments/<experiment name>/run_<timestamp>` folder.


## 📦 Model Packages

| Package | What it does |
| --- | --- |
| [v0_naive_predictor](models/v0_naive_predictor) | Retrieves earlier papers using OpenAlex embeddings and combines cosine similarity with time decay into an uncalibrated novelty index. Serves as a demonstration of the local-to-remote pipeline. |
| [v0_correlation_predictor](models/v0_correlation_predictor) | Averages Pearson correlations across embedding coordinates between a submission and papers published before its submission year. Measures similarity to prior literature without learning a novelty rating. |
| [v3_emb_predictor](models/v3_emb_predictor) | Tests similarity, time decay and optional citation measures against novelty ratings using SBERT or OpenAlex embeddings. Includes reviewer agreement, grouped regression and ridge benchmarks. |
| [v5_emb_predictor_with_time](models/v5_emb_predictor_with_time) | Learns novelty ratings from a submission and its retrieved context using SBERT or OpenAlex embeddings. Tests transformer models with absolute and relative time embeddings. |
