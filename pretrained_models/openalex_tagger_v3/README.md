# OpenAlex tagger V3

Download the [official V3 assets](https://github.com/ourresearch/openalex-concept-tagging/blob/main/V3/README.md), then convert them from the project root:

```bash
python -m pretrained_models.openalex_tagger_v3.get_openalex_tagger_v3
python -m pretrained_models.openalex_tagger_v3.convert_openalex_tagger_v3
```

- Downloads go to `data/openalex_tagger_v3/original/`; converted assets go to `data/openalex_tagger_v3/converted/`.
- The downloaded `.pkl` vocabularies are read automatically. Conversion exports NumPy weights, generated `model.json` and `vocabulary.json`, reference predictions and `verification.json`.
- Verification compares eight input cases against the original TensorFlow 1,024-dimensional embedding and all 65,027 concept probabilities.
- Preprocessing follows the official V3 deployment: shared title/abstract vocabulary, punctuation removed from text, journal names lowercased, and document type `Journal`.
- NumPy inference supports the full classifier and the `layer_norm_3` embedding. It retains V3's unmasked padding behaviour and limits internal batches to four records to control memory.
- The TensorFlow graph loader bypasses legacy Python optimiser restoration.

## Dependencies

| Script or module | Requirements |
| --- | --- |
| `get_openalex_tagger_v3` | Python standard library |
| `model_numpy` and `modules/numpy_graph` | `requirements.txt` |
| `model` and `convert_openalex_tagger_v3` | `requirements_conversion.txt` |

```bash
PYTHON=python3 bash utility/environment_helper.sh install pretrained_models/openalex_tagger_v3/requirements_conversion.txt
```
