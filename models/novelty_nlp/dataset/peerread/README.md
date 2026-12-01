# PeerRead

> [!NOTE]
> We interpret `ORIGINALITY` as novelty to carry out our experiment. It is a reviewer-assessed proxy, not an objective novelty measurement.

- Source: [allenai/PeerRead](https://github.com/allenai/PeerRead), ACL 2017 and CoNLL 2016. Downloaded files and venue licences retain their upstream layout under `data/novelty_nlp/peerread/raw`; `acquisition.json` records the exact commit.

```bash
python -m models.novelty_nlp.dataset.peerread.get_peerread
python -m models.novelty_nlp.dataset.peerread.process_peerread
```

- Output: `data/novelty_nlp/peerread/submissions.csv`, one row per manuscript, plus `.meta.json` counts and provenance. Existing outputs are not overwritten.
- Validated snapshot: 159 labelled manuscripts (137 ACL, 22 CoNLL); 158 have both title and abstract. One incomplete manuscript is retained for auditing. These small evaluation splits will produce uncertain estimates.
- `ORIGINALITY` is the mean of finite scores from unique, non-meta, non-annotated reviews. Individual scores, their count and population standard deviation are retained. No score normalisation or cross-venue calibration is applied. Missing scores remain missing.
- Title, abstract, venue, source split and full source JSON are preserved. Review text and ratings must not become encoder inputs. Unlabelled papers remain available; supervised training must select labelled records with usable title/abstract text.
- Exact submission/publication dates are unavailable in these subsets. `publication_date` remains empty and `venue_year` is separate metadata. A dictionary ending in 2016 is not automatically safe for CoNLL 2016: retrieval needs an explicit historical cutoff and query/version deduplication.
- Preserve manuscript grouping when splitting; review scores from the same paper must never cross training and evaluation partitions. Original train/dev/test membership is retained, not recomputed.

```python
from models.novelty_nlp.dataset.peerread.dataset import PeerReadDataset

dataset = PeerReadDataset('./data/novelty_nlp/peerread/submissions.csv')
for batch in dataset.batches(batch_size = 16):
    pass
```
