# file: process_openalex.py
# Prepare public records and reconstruct inverted-index abstracts
# run with `python -m dataset.openalex_dataset.process_openalex`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
SOURCE_PATH = './data/openalex_dataset/raw'
OUTPUT_PATH = './data/openalex_dataset/works.csv'
# ============================================

# import libraries
import argparse
import csv
import json
from pathlib import Path
from utility.dates import date_string
from utility.logging import log


def process(source: Path, output: Path) -> None:
    # Stream the raw works and preserve all original fields as a JSON column
    files = sorted(source.glob('*.jsonl'))
    if not files:
        raise FileNotFoundError(f'No JSONL source files in {source}.')
    output.parent.mkdir(parents = True, exist_ok = True)
    if output.exists():
        raise FileExistsError(output)
    seen, count = set(), 0
    temporary = output.with_suffix('.csv.tmp')
    with temporary.open('w', encoding = 'utf-8', newline = '') as stream:
        writer = csv.DictWriter(stream, fieldnames = ['openalex_id', 'title', 'abstract', 'journal',
                                                      'publication_date', 'doc_type', 'source_json'])
        writer.writeheader()
        for path in files:
            with path.open(encoding = 'utf-8') as raw:
                for line in raw:
                    work = json.loads(line)
                    identifier = work['id']
                    if identifier in seen:
                        continue
                    seen.add(identifier)
                    inverted = work.get('abstract_inverted_index') or {}
                    positioned = sorted((position, word) for word, positions in inverted.items() for position in positions)
                    writer.writerow({'openalex_id': identifier, 'title': work.get('display_name') or '',
                                     'abstract': ' '.join(word for _, word in positioned),
                                     'journal': work.get('_journal_code', ''),
                                     'publication_date': date_string(work['publication_date']),
                                     'doc_type': work.get('type', ''), 'source_json': json.dumps(work)})
                    count += 1
    temporary.replace(output)
    # Keep acquisition scope alongside the CSV so a limited access sample is not mistaken for a full corpus
    acquisition = source / 'acquisition.json'
    provenance = json.loads(acquisition.read_text()) if acquisition.is_file() else {'complete_requested_range': None}
    provenance.update({'unique_records': count, 'source_files': [path.name for path in files]})
    output.with_suffix('.meta.json').write_text(json.dumps(provenance, indent = 2) + '\n')
    log(f'Prepared {count} unique works at {output}.')


# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Convert OpenAlex JSONL works into the shared CSV layout.')
    parser.add_argument('--source', type = Path, default = SOURCE_PATH)
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    arguments = parser.parse_args()
    process(arguments.source, arguments.output)
