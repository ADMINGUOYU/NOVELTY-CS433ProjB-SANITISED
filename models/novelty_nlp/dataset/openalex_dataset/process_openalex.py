# file: process_openalex.py
# Reconstruct OpenAlex abstracts and preserve paper metadata in a common CSV layout
# run with `python -m models.novelty_nlp.dataset.openalex_dataset.process_openalex`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
SOURCE_PATH = './data/novelty_nlp/openalex_dataset/raw'
OUTPUT_PATH = './data/novelty_nlp/openalex_dataset/works.csv'
# ============================================

# import libraries
import argparse
import csv
import json
from pathlib import Path
from utility.logging import log


# [Function] Convert raw records while retaining provenance and unfilled fields
def process(source: Path, output: Path) -> None:
    files = sorted(source.glob('*.jsonl'))
    if not files:
        raise FileNotFoundError(f'No JSONL files in {source}.')
    if list(source.glob('*.jsonl.tmp')):
        raise ValueError('Raw acquisition contains unfinished source files.')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents = True, exist_ok = True)
    fields = ['openalex_id', 'doi', 'title', 'abstract', 'abstract_source', 'journal', 'venue_code',
              'source_id', 'source_type', 'publication_date', 'doc_type', 'source_json']
    temporary = output.with_suffix('.csv.tmp')
    seen = set()
    count, duplicates, missing, malformed = 0, 0, 0, 0
    with temporary.open('w', encoding = 'utf-8', newline = '') as stream:
        writer = csv.DictWriter(stream, fieldnames = fields)
        writer.writeheader()
        for path in files:
            with path.open(encoding = 'utf-8') as raw:
                for line in raw:
                    work = json.loads(line)
                    identifier = (work.get('id') or '').strip()
                    if not identifier:
                        raise ValueError(f'A work in {path} has no OpenAlex ID.')
                    if identifier in seen:
                        duplicates += 1
                        continue
                    seen.add(identifier)
                    # Only accept a well-formed inverted index; malformed abstracts can be filled later.
                    inverted = work.get('abstract_inverted_index') or {}
                    abstract = ''
                    try:
                        positioned = [(position, word) for word, positions in inverted.items() for position in positions]
                        positions = [position for position, _ in positioned]
                        if any(type(position) is not int or position < 0 for position in positions):
                            raise ValueError('Invalid abstract position.')
                        if len(set(positions)) != len(positions) or (positions and max(positions) != len(positions) - 1):
                            raise ValueError('Repeated or missing abstract positions.')
                        abstract = ' '.join(word for _, word in sorted(positioned))
                    except (AttributeError, TypeError, ValueError):
                        malformed += 1
                    venue = (work.get('primary_location') or {}).get('source') or {}
                    doi = (work.get('doi') or '').strip().lower()
                    doi = doi.removeprefix('https://doi.org/').removeprefix('http://doi.org/').removeprefix('doi:').strip()
                    writer.writerow({'openalex_id': identifier, 'doi': doi,
                                     'title': work.get('display_name') or work.get('title') or '',
                                     'abstract': abstract, 'abstract_source': 'openalex' if abstract else '',
                                     'journal': venue.get('display_name') or '',
                                     'venue_code': work.get('_venue_code', ''),
                                     'source_id': venue.get('id') or work.get('_requested_source_id', ''),
                                     'source_type': venue.get('type') or '',
                                     'publication_date': work.get('publication_date') or '',
                                     'doc_type': work.get('type') or '', 'source_json': json.dumps(work, ensure_ascii = True)})
                    count += 1
                    missing += int(not abstract)
    temporary.replace(output)
    acquisition = source / 'acquisition.json'
    provenance = json.loads(acquisition.read_text()) if acquisition.is_file() else {'complete_requested_range': None}
    provenance.update({'unique_records': count, 'duplicate_ids': duplicates, 'missing_abstracts': missing,
                       'malformed_abstracts': malformed, 'source_files': [path.name for path in files]})
    output.with_suffix('.meta.json').write_text(json.dumps(provenance, indent = 2) + '\n')
    log(f'Prepared {count} unique works; {missing} lack an abstract: {output}.', 'OK')


# [Main] Parse paths and prepare the public corpus
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Prepare NLP OpenAlex records and reconstruct their abstracts.')
    parser.add_argument('--source', type = Path, default = SOURCE_PATH)
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    args = parser.parse_args()
    process(args.source, args.output)
