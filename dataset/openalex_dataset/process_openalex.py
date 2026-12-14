# file: process_openalex.py
# Prepare public records, reconstruct abstracts and expose descriptive metadata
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


# Function (process) - convert raw journal records into the shared CSV layout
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
        # Keep canonical input fields; metadata remains available without parsing source_json.
        # Citation counts and rankings describe the acquisition snapshot, not the historical cutoff.
        writer = csv.DictWriter(stream, fieldnames = ['openalex_id', 'title', 'abstract', 'journal',
                                                      'publication_date', 'doc_type', 'source_json',
                                                      'doi', 'year', 'language', 'is_retracted',
                                                      'cited_by_count', 'fwci', 'citation_percentile',
                                                      'is_top_1_pct', 'is_top_10_pct', 'referenced_works_count',
                                                      'authors', 'domains', 'fields', 'sub_fields', 'topics',
                                                      'keywords', 'keywords_score', 'referenced_works', 'related_works'])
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
                    # Flatten descriptive lists for inspection; retain the raw object for exact recovery.
                    topics = work.get('topics') or []
                    keywords = work.get('keywords') or []
                    percentile = work.get('citation_normalized_percentile') or {}
                    row = {'openalex_id': identifier, 'title': work.get('display_name') or work.get('title') or '',
                           'abstract': ' '.join(word for _, word in positioned),
                           'journal': work.get('_journal_code', ''),
                           'publication_date': date_string(work['publication_date']),
                           'doc_type': work.get('type', ''), 'source_json': json.dumps(work),
                           'doi': work.get('doi'), 'year': work.get('publication_year'),
                           'language': work.get('language'), 'is_retracted': work.get('is_retracted'),
                           'cited_by_count': work.get('cited_by_count'), 'fwci': work.get('fwci'),
                           'citation_percentile': percentile.get('value'),
                           'is_top_1_pct': percentile.get('is_in_top_1_percent'),
                           'is_top_10_pct': percentile.get('is_in_top_10_percent'),
                           'referenced_works_count': work.get('referenced_works_count'),
                           'authors': '; '.join(name for item in (work.get('authorships') or [])
                                               if (name := (item.get('author') or {}).get('display_name'))),
                           'topics': '; '.join(item['display_name'] for item in topics if item.get('display_name')),
                           'keywords': '; '.join(item.get('display_name') or '' for item in keywords),
                           'keywords_score': '; '.join(str(item['score']) if item.get('score') is not None else ''
                                                      for item in keywords),
                           'referenced_works': '; '.join(filter(None, work.get('referenced_works') or [])),
                           'related_works': '; '.join(filter(None, work.get('related_works') or []))}
                    for column, level in [('domains', 'domain'), ('fields', 'field'), ('sub_fields', 'subfield')]:
                        row[column] = '; '.join(name for item in topics if (name := (item.get(level) or {}).get('display_name')))
                    writer.writerow(row)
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
