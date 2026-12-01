# file: clean_openalex.py
# Clean NLP abstracts and filter invalid, non-research and duplicate reference records
# run with `python -m models.novelty_nlp.dataset.openalex_dataset.clean_openalex`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
# Input and output paths
SOURCE_PATH = './data/novelty_nlp/openalex_dataset/works_filled.csv'
OUTPUT_PATH = './data/novelty_nlp/openalex_dataset/works_clean.csv'

# Historical scope and content filters; individual query dates still govern retrieval
LAST_DATE = '2016-12-31'
KEEP_TYPES = ('article', 'review', 'conference-paper', 'proceedings-article')
KEEP_LANGUAGES = ('en',)
# ============================================

# import libraries
import argparse
import csv
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path
from models.novelty_nlp.dataset.dataset import CSVDataset
from utility.dates import date_string
from utility.logging import log

# Conservative NLP filters; do not strip scientific discussion of funding, history or acceptance.
EDITOR_NOTES = re.compile(r'^(?:preface|foreword|front matter|back matter|table of contents|'
                          r'organising committee|organizing committee|program committee|programme committee|'
                          r'list of reviewers|call for papers)(?:\s*[:.\-].*)?$', re.I)
BOILERPLATE = re.compile(r'(?:\bCopyright\s+(?:\(c\)|\u00a9|\d{4})|\u00a9\s*\d{4}|'
                         r'\bThis (?:work|article) is licensed under a Creative Commons).*$', re.I)


# [Function] Remove markup and normalise whitespace without altering scientific wording
def clean_text(text: str, abstract: bool = True) -> str:
    # Remove tags before unescaping entities, preserving escaped mathematical comparisons.
    text = re.sub(r'</?[A-Za-z][^>]*>', ' ', text or '')
    text = re.sub(r'\s+', ' ', html.unescape(text)).strip()
    if abstract:
        text = BOILERPLATE.sub('', text)
        text = re.sub(r'^Abstract\s*[:.]?\s+', '', text, flags = re.I)
    return text.strip()


# [Function] Return the first exclusion reason; missing abstracts are checked last for filling
def check(row: dict, work: dict, last_date: str = LAST_DATE) -> str | None:
    try:
        when = date_string(row['publication_date'])
    except (KeyError, ValueError, TypeError):
        return 'invalid_date'
    if when > last_date:
        return 'after_last_date'
    if work.get('is_retracted'):
        return 'retracted'
    if work.get('is_paratext'):
        return 'paratext'
    if work.get('language') not in KEEP_LANGUAGES:
        return 'unknown_language' if not work.get('language') else 'not_english'
    if row['doc_type'] not in KEEP_TYPES:
        return 'not_research_type'
    if not row['title']:
        return 'no_title'
    if EDITOR_NOTES.fullmatch(row['title']):
        return 'editor_note'
    if not row['abstract']:
        return 'no_abstract'
    return None


# [Function] Filter and deduplicate records with an exclusion audit and inherited provenance
def clean(source: Path, output: Path, last_date: str = LAST_DATE) -> None:
    last_date = date_string(last_date)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents = True, exist_ok = True)
    with source.open(encoding = 'utf-8-sig', newline = '') as stream:
        fields = next(csv.reader(stream))
    removed, venues = Counter(), Counter()
    seen_ids, seen_dois, seen_text = set(), set(), set()
    total, kept = 0, 0
    temporary = output.with_suffix('.csv.tmp')
    audit_temporary = output.with_suffix('.removed.csv.tmp')
    with temporary.open('w', encoding = 'utf-8', newline = '') as stream, \
         audit_temporary.open('w', encoding = 'utf-8', newline = '') as audit:
        writer = csv.DictWriter(stream, fieldnames = fields)
        writer.writeheader()
        excluded = csv.writer(audit)
        excluded.writerow(['openalex_id', 'venue_code', 'publication_date', 'doc_type', 'reason'])
        for row in CSVDataset(source):
            total += 1
            work = json.loads(row['source_json'])
            row['title'] = clean_text(row['title'], abstract = False)
            row['abstract'] = clean_text(row['abstract'])
            reason = check(row, work, last_date)
            identifier = row['openalex_id'].strip()
            doi = row.get('doi', '').strip().lower()
            # Exact text matching avoids merging papers merely because their titles resemble one another.
            text_key = hashlib.sha256((row['title'].casefold() + '\n' + row['abstract'].casefold()).encode()).hexdigest()
            if reason is None:
                if not identifier:
                    reason = 'no_id'
                elif identifier in seen_ids or (doi and doi in seen_dois) or text_key in seen_text:
                    reason = 'duplicate'
            if reason:
                removed[reason] += 1
                excluded.writerow([identifier, row['venue_code'], row['publication_date'], row['doc_type'], reason])
                continue
            # Retain the first eligible record in source order, recording all duplicate exclusions.
            seen_ids.add(identifier)
            if doi:
                seen_dois.add(doi)
            seen_text.add(text_key)
            row['publication_date'] = date_string(row['publication_date'])
            writer.writerow(row)
            kept += 1
            venues[row['venue_code']] += 1
    temporary.replace(output)
    audit_temporary.replace(output.with_suffix('.removed.csv'))
    metadata = source.with_suffix('.meta.json')
    provenance = json.loads(metadata.read_text()) if metadata.is_file() else {'complete_requested_range': None}
    provenance['cleaning'] = {'source': source.name, 'last_date': last_date,
                              'keep_types': list(KEEP_TYPES), 'keep_languages': list(KEEP_LANGUAGES),
                              'input_records': total, 'removed': dict(removed), 'kept_records': kept,
                              'venues': dict(venues), 'deduplication': 'OpenAlex ID, DOI or exact cleaned title and abstract; first eligible row.'}
    output.with_suffix('.meta.json').write_text(json.dumps(provenance, indent = 2) + '\n')
    for reason, count in removed.items():
        log(f'Removed {count} works: {reason}.')
    log(f'Kept {kept} of {total} works at {output}.', 'OK')


# [Main] Parse paths and apply reference-corpus filters
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Clean and filter historical NLP reference papers.')
    parser.add_argument('--source', type = Path, default = SOURCE_PATH)
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    parser.add_argument('--last-date', default = LAST_DATE)
    args = parser.parse_args()
    clean(args.source, args.output, args.last_date)
