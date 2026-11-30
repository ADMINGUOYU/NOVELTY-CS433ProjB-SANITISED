# Implementation guide

> [!TIP]
> We assume everything is a python package, so do not forget to add `__init__.py` files to each directory.

For more information, kindly refer to implementation sample: `models/v0_naive_predictor`

## Adding a model

- Create `models/<model_name>/`
- Put local pipeline in `pipeline.py`.
- Put remote pipeline in `remote_pipeline.py`.
- Put model logic in `network.py` (if any).
- Put run management (result folder creating, ...) in `runtime.py` (refer to existing `runtime.py` for examples).
- Put model-specific encoders, weight adapters and other components (i.e. if you need a data loader / splitter) under `modules/`.
- Reuse `dataset/`, `utility/` and `models/ML/` for shared functionality.
- Add `run.sh` and `remote_run.sh` to launch the local and remote pipelines. (as well as experiments, if any).
- Use `utility/environment_helper.sh` to manage the root `.venv`. Local `requirements.txt` includes `-r ../../requirements.txt`; `remote_requirements.txt` lists remote dependencies independently.

## Package a local run

- List required project paths in `remote_required_files.txt`. Call `utility.packer.pack_run(run_dir, files, remap = ...)`; it preserves repository-relative paths by default. Remap entries use `{destination_inside_run: source_path}`.
- Call `build_wheelhouse(run_dir, requirements, ...)` for remote dependency wheels. Match the target Python version, CPU and OS; do not copy `.venv`.
- Keep configuration and assets at portable paths such as `./data/...`. Generate any model-specific rebuild command in the pipeline and write the bundle manifest after all files are ready.
- Save runs under `results/<model_name>/local/` or `remote/` (check `runtime.py` for examples).

## Add experiments

- Put each experiment in `experiments/<experiment_name>.py` with a matching `.sh` launcher.
- Let outer `run.sh` or `remote_run.sh` call the experiment script with `--experiment <experiment_name>` OR you can just streamline the whole process.

## Add a dataset / data source

- Create `dataset/<dataset_name>/`
- Subclass `dataset.py` with `dataset.Dataset`; implement a re-iterable `__iter__()` yielding dictionaries. The base class provides `batches()`.
- Preserve source fields and expose the fields needed by the model. For v0: `id`, `title`, `abstract`, `journal`, `publication_date` (`YYYY-MM-DD`) and `is_public`. Keep labels separate from encoder inputs.
- Default download and process paths are under `data/<dataset_name>/`.
- Add shared acquisition dependencies to the root `requirements.txt` (if any)

## Add a pre-trained model and weight adapter

Refer to existing `pretrained_models/openalex_tagger_v3`
