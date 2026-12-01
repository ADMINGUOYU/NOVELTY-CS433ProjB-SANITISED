# OpenAlex V3 (PyTorch)

- `model.py` reproduces the original inference architecture with native PyTorch operations. Its default output is the 1024-dimensional `layer_norm_3` embedding, without L2 normalisation. It supports CPU, CUDA and autograd; TensorFlow is only needed during conversion.
- Conversion reads `data/openalex_tagger_v3/original/model` and its sibling vocabularies. It writes `encoder.pt`, `classifier.pt`, `vocabulary.json`, `reference.npz` and `verification.json` under `data/novelty_nlp/openalex_tagger_v3`. Existing output folders are not overwritten.

```bash
python -m pip install -r models/novelty_nlp/modules/openalex_tagger_v3/requirements_conversion.txt
python -m models.novelty_nlp.modules.openalex_tagger_v3.convert_openalex_tagger_v3
```

> [!NOTE]
> To uninstall, run:
> ```bash
> python -m pip uninstall tensorflow-cpu
> ```

```python
import torch
from models.novelty_nlp.modules.openalex_tagger_v3.model import OpenAlexTagger

model = OpenAlexTagger.from_pretrained(device = 'cpu')
inputs = model.tokenise([{'title': 'Neural language models', 'abstract': 'Learning text representations.',
                          'journal': 'Computational Linguistics'}])
with torch.inference_mode():
    embeddings = model(inputs)
```

- Use `device = 'cuda'` when a compatible GPU is available. Tokenisation places inputs on the model's device. Batch size and thread settings remain caller decisions; the model imposes no thread limits.
- For concept probabilities, load with `include_classifier = True` and call `model(inputs, output = 'probabilities')`. The default embedding model does not load the large classifier. Probability columns retain upstream order; concept names are not decoded here.
- Title and abstract share the original word vocabulary. Text is lowercased, punctuation is replaced with spaces, and sequences are truncated/padded to 32/256 tokens. Padding, unknown and missing IDs are 0/1/2. Journals are lowercased; document types retain upstream spelling. The default document type is `Journal`, matching the existing pipeline; an explicit `doc_type` overrides it. Unknown categories use ID 1.
- Six attention heads each have width 10 despite the 64-dimensional hidden state. Padding participates in attention and pooling. No new attention mask, dropout or output normalisation is introduced. This preserves inference behaviour; any fine-tuning regularisation is a separate experimental choice.
- Conversion checks both embeddings and all 65,027 concept probabilities against TensorFlow on eight deterministic cases, including ordinary, missing, unknown, padded and full-length inputs. Weights are published only if float32 parity passes (`rtol = 1e-4`, `atol = 1e-5`). The shared original-graph loader is used only by the converter.
- For a frozen encoder feeding a trainable regressor, use `model.requires_grad_(False)` and `torch.no_grad()` around encoding. The forward method itself preserves autograd for optional fine-tuning.
