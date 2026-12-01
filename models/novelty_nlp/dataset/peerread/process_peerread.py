# file: process_peerread.py
# Preserve one row per manuscript and aggregate genuine reviewer ORIGINALITY scores
# run with `python -m models.novelty_nlp.dataset.peerread.process_peerread`

from __future__ import annotations

# [SETUP] ====================================
# Input and output paths
INPUT_PATH = './data/novelty_nlp/peerread/raw'
OUTPUT_PATH = './data/novelty_nlp/peerread/submissions.csv'

# Venue labels and years are metadata, not exact submission dates
VENUES = {'acl_2017': ('ACL', 2017), 'conll_2016': ('CoNLL', 2016)}
# ============================================

# import libraries
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from utility.logging import log


# [Function] Retain raw labels, source splits and the full source JSON for auditing
def process(source: Path, output: Path) -> None:
    metadata_path = output.with_suffix('.meta.json')
    if output.exists() or metadata_path.exists():
        raise FileExistsError(f'Output already exists for {output}.')
    acquisition = json.loads((source / 'acquisition.json').read_text(encoding = 'utf-8'))
    if not acquisition['complete']:
        raise ValueError('PeerRead acquisition is incomplete.')
    fields = ['id', 'source_id', 'title', 'abstract', 'journal', 'venue_year', 'subset', 'split',
              'publication_date', 'ORIGINALITY', 'ORIGINALITY_scores', 'ORIGINALITY_count',
              'ORIGINALITY_std', 'review_count', 'source_path', 'source_json']
    counts = Counter()
    seen = set()
    output.parent.mkdir(parents = True, exist_ok = True)
    temporary = output.with_suffix('.csv.tmp')
    with temporary.open('w', encoding = 'utf-8', newline = '') as stream:
        writer = csv.DictWriter(stream, fieldnames = fields)
        writer.writeheader()
        for relative in sorted(acquisition['files']):
            path = Path(relative)
            if len(path.parts) != 5 or path.parts[3] != 'reviews' or path.suffix != '.json':
                continue
            subset, split = path.parts[1:3]
            venue, year = VENUES[subset]
            paper = json.loads((source / path).read_text(encoding = 'utf-8'))
            source_id = str(paper.get('id', path.stem))
            identifier = f'peerread:{subset}:{source_id}'
            if identifier in seen:
                raise ValueError(f'Duplicate manuscript across source splits: {identifier}.')
            seen.add(identifier)
            scores = []
            unique_reviews = set()
            reviews = paper.get('reviews') or []
            for review in reviews:
                # Exclude meta reviews and annotations; exact repeated reviews count only once.
                signature = json.dumps(review, sort_keys = True)
                if signature in unique_reviews:
                    counts['duplicate_reviews'] += 1
                    continue
                unique_reviews.add(signature)
                if any(str(review.get(key, '')).lower() in ('true', '1', 'yes')
                       for key in ('is_meta_review', 'IS_ANNOTATED')):
                    counts['excluded_reviews'] += 1
                    continue
                value = review.get('ORIGINALITY')
                if value is None or value == '':
                    continue
                try:
                    if isinstance(value, bool):
                        raise ValueError
                    score = float(value)
                    if not math.isfinite(score):
                        raise ValueError
                except (TypeError, ValueError):
                    counts['invalid_scores'] += 1
                    continue
                scores.append(score)
            # Keep missing dates blank; venue years must not silently become publication dates.
            writer.writerow({'id': identifier, 'source_id': source_id,
                             'title': str(paper.get('title') or '').strip(),
                             'abstract': str(paper.get('abstract') or '').strip(),
                             'journal': venue, 'venue_year': year, 'subset': subset, 'split': split,
                             'publication_date': '', 'ORIGINALITY': mean(scores) if scores else '',
                             'ORIGINALITY_scores': json.dumps(scores), 'ORIGINALITY_count': len(scores),
                             'ORIGINALITY_std': pstdev(scores) if scores else '', 'review_count': len(reviews),
                             'source_path': relative, 'source_json': json.dumps(paper, ensure_ascii = True)})
            counts['papers'] += 1
            counts[f'{subset}/{split}'] += 1
            counts['labelled_papers' if scores else 'unlabelled_papers'] += 1
    temporary.replace(output)
    metadata = {'acquisition': acquisition, 'counts': dict(counts),
                'target': 'Mean finite ORIGINALITY over unique non-meta, non-annotated reviews.',
                'date_policy': 'Exact dates unavailable; venue_year is not a submission date.'}
    metadata_path.write_text(json.dumps(metadata, indent = 2) + '\n', encoding = 'utf-8')
    log(f'Processed {counts["papers"]} papers; {counts["labelled_papers"]} have ORIGINALITY: {output}.', 'OK')


# [Main] Process downloaded review files
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Prepare PeerRead manuscript records and ORIGINALITY targets.')
    parser.add_argument('--input', type = Path, default = INPUT_PATH)
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    args = parser.parse_args()
    process(args.input, args.output)
