# OpenAlex tagger V3


Download all V3 assets:

```bash
python -m pretrained_models.openalex_tagger_v3.get_openalex_tagger_v3
```

The script lists and downloads every file under `s3://openalex-public-models/openalex-concept-tagger-model-files/V3/`, as linked by the [official V3 documentation](https://github.com/ourresearch/openalex-concept-tagging/blob/main/V3/README.md).

Files go into `data/openalex_tagger_v3/original/` (default), retaining the upstream layout (including `model/saved_model.pb` and `model/variables/`).

The later release-specific extraction should produce a `numpy_graph_v1` specification with `inputs`, `nodes`, `source_variables` (local weight names to SavedModel variable names), `output`, and `embedding_output`. Supported inference operations are explicit in `modules/numpy_graph.py`; unsupported operations raise an error.

> [!IMPORTANT]
> Masked pooling, custom text layers and other upstream operations must be implemented and parity-tested before use. The complete classifier can be represented by an output node.

`convert_openalex_tagger_v3` exports named variables to individual `.npy` files and requires independent upstream reference activations (`expected_embedding` plus input arrays in an NPZ) to check parity. Supply the same verified JSON vocabularies used to produce those inputs. `vocabulary.json` contains `text`, `journal`, `doc_type` maps; the model manifest also needs a `preprocessing` object with `title_length`, `abstract_length` and `doc_type`. The supplied baseline suggests 32/256 tokens and `Journal`, but these are not assumed to prove the upstream architecture.

## Dependencies


| Script or module | Dependencies | Requirements file |
| --- | --- | --- |
| `get_openalex_tagger_v3` | Python standard library only | No extra installation needed |
| `model_numpy` and `modules/numpy_graph` | NumPy | `requirements.txt` |
| `model` and `convert_openalex_tagger_v3` | NumPy and TensorFlow CPU | `requirements_conversion.txt` |

> [!TIP]
> To install into the project `.venv`:
> 
> ```bash
> PYTHON=python3 bash utility/environment_helper.sh install pretrained_models/openalex_tagger_v3/requirements.txt
> ```
> use `requirements_conversion.txt` for conversion dependencies.

`tensorflow-cpu==2.20.0` is a Linux / Python 3.10-3.13 conversion baseline compatible with the shared NumPy pin.

No separate Keras installation is requested by these scripts: the loader uses `tf.saved_model.load`, and pip installs TensorFlow's own dependencies.
