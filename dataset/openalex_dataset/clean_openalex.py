# file: clean_openalex.py
# Filter processed public records and remove publisher text from abstracts
# run with `python -m dataset.openalex_dataset.clean_openalex`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
SOURCE_PATH = './data/openalex_dataset/works_filled.csv'   # output of fill_crossref (missing abstracts filled)
OUTPUT_PATH = './data/openalex_dataset/works_clean.csv'
LAST_DATE = '2022-12-31'            # submissions end in 2022; later papers are never prior work
KEEP_TYPES = ('article', 'review')  # drops book reviews, editorials, errata, ...
# ============================================

# import libraries
import argparse
import csv
import html
import json
import re
from collections import Counter
from pathlib import Path
from dataset.dataset import CSVDataset
from utility.dates import date_string
from utility.logging import log


# Publisher text appended to abstracts (not written by the authors)
BOILERPLATE = [re.compile(pattern, re.I) for pattern in (
    r'This work is licensed under a Creative Commons.*$',     # OS licence text, to the end
    r'(?:Copyright\s*)?\u00a9.*$',                            # Wiley / INFORMS copyright, to the end
    r'This paper (?:was|has been) accepted (?:by|for) .*$',   # MS editor + department, to the end (names
                                                              # like "Mary E. Barth" contain dots)
    r'[^.]*supplemental material[^.]*?https?://\S+\s*\.?',    # MS data / appendix links
    r'[^.]*\bavailable (?:at|from|online at) https?://\S+\s*\.?',  # "The online appendix is available at https://..."
    r'(?:Research|Managerial) Summary:\s*',                   # SMJ section labels (text kept)
    r'Copyright of [^.]*?all rights reserved\.?',             # AOM database copyright line
    r'\b(?:We|I|The authors?)\s+(?:(?:would like to|wish to|want to|gratefully|sincerely|also)\s+)*(?:thank|acknowledge|express (?:our|my|their) (?:appreciation|gratitude|thanks))\b.*$',
)]
# INFORMS end sections (MS, OS), removed from the label to the end. Case-sensitive on purpose:
# "organizational history: ..." in a real abstract must stay.
TAIL_SECTIONS = re.compile(r'\b(?:History|Funding|Acknowledgements?|Acknowledgments?|Conflict of Interest Statement|Open Access Statement'
                           r'|Data Ethics & Reproducibility Note|Supplemental Material): .*$')
# Editor notes, announcements and lists that OpenAlex types as "article"
EDITOR_NOTES = re.compile(r"^(?:editor'?s'? comments|from the (?:managing )?editors?\b"
                          r"|\d{4} (?:outside )?reviewers|notice of correction"
                          r"|management insights|publications received|about (?:the )?authors?\b"
                          r"|amr writers'? theory development workshop|academy of management annual meeting)", re.I)
# Secondary copies (JSTOR, SSRN); when a paper is stored twice, the publisher copy is kept
SECONDARY_DOI = ('https://doi.org/10.2307/', 'https://doi.org/10.2139/')


# Function (clean_text) - remove HTML and publisher text, normalise whitespace
def clean_text(text: str) -> str:
    text = re.sub(r'<[^>]+>', ' ', html.unescape(text or ''))
    text = re.sub(r'\s+', ' ', text)                          # one line, so ".*$" reaches the end
    for pattern in BOILERPLATE + [TAIL_SECTIONS]:
        text = pattern.sub(' ', text)
    return re.sub(r'\s+', ' ', text).strip()


# Function (check) - return the first filter a record fails, or None if it is kept
def check(row: dict, work: dict, last_date: str) -> str | None:
    if work.get('language') != 'en':
        return 'not_english'            # e.g. Polish / Russian papers wrongly filed under MS
    if row['doc_type'] not in KEEP_TYPES:
        return 'not_article_or_review'
    if work.get('is_retracted'):
        return 'retracted'
    if EDITOR_NOTES.search(row['title']):
        return 'editor_note'
    if not row['abstract']:
        return 'no_abstract'
    if row['publication_date'] > last_date:
        return 'after_last_date'
    return None


# Function (clean) - filter works.csv and write the cleaned copy
def clean(source: Path, output: Path, last_date: str = LAST_DATE) -> None:
    # error checking
    last_date = date_string(last_date)
    if not source.is_file():
        raise FileNotFoundError(f'{source} not found; run process_openalex and fill_crossref first.')
    if output.exists():
        raise FileExistsError(output)
    removed = Counter()

    # Pass 1: choose one record per (journal, normalised title, year, full normalised abstract).
    # Full abstracts preserve distinct papers sharing a title and opening paragraph.
    total, best, log_rows, passed = 0, {}, [], []
    for row in CSVDataset(source):
        total += 1
        work = json.loads(row['source_json'])
        row['title'], row['abstract'] = clean_text(row['title']), clean_text(row['abstract'])
        info = [row['openalex_id'], row['journal'], row['publication_date'], row['doc_type']]
        reason = check(row, work, last_date)
        if reason:
            removed[reason] += 1
            log_rows.append(info + [reason])
            continue
        passed.append(info)
        key = (row['journal'], re.sub(r'[^a-z0-9]+', ' ', row['title'].lower()).strip(),
               row['publication_date'][:4], re.sub(r'[^a-z0-9]+', '', row['abstract'].lower()))
        rank = int((work.get('doi') or '').startswith(SECONDARY_DOI))
        if key not in best or rank < best[key][0]:
            best[key] = (rank, row['openalex_id'])
    keep = {identifier for _, identifier in best.values()}
    removed['duplicate'] = total - sum(removed.values()) - len(keep)
    log_rows += [info + ['duplicate'] for info in passed if info[0] not in keep]

    # Pass 2: stream the kept records into a temporary file, then move it into place
    with source.open(encoding = 'utf-8-sig', newline = '') as stream:
        fieldnames = next(csv.reader(stream))
    temporary = output.with_suffix('.csv.tmp')
    with temporary.open('w', encoding = 'utf-8', newline = '') as stream:
        writer = csv.DictWriter(stream, fieldnames = fieldnames)
        writer.writeheader()
        for row in CSVDataset(source):
            if row['openalex_id'] in keep:
                row['title'], row['abstract'] = clean_text(row['title']), clean_text(row['abstract'])
                writer.writerow(row)
    temporary.replace(output)

    # Keep the filter counts alongside the CSV (numbers for the report), in filter order
    order = ['not_english', 'not_article_or_review', 'retracted', 'editor_note',
             'no_abstract', 'after_last_date', 'duplicate']
    removed = {reason: removed[reason] for reason in order}
    summary = {'source': source.name, 'last_date': last_date, 'keep_types': list(KEEP_TYPES),
               'deduplication': ['journal', 'normalised_title', 'year', 'normalised_full_abstract'],
               'input_records': total, 'removed': removed, 'kept_records': len(keep)}
    output.with_suffix('.meta.json').write_text(json.dumps(summary, indent = 2) + '\n')
    # One row per removed record and its reason (small; used for checks and plots)
    with output.with_suffix('.removed.csv').open('w', encoding = 'utf-8', newline = '') as stream:
        writer = csv.writer(stream)
        writer.writerow(['openalex_id', 'journal', 'publication_date', 'doc_type', 'reason'])
        writer.writerows(log_rows)
    for reason, count in removed.items():
        log(f'Removed {count} works: {reason}.')
    log(f'Kept {len(keep)} of {total} works at {output}.', 'OK')


# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Filter processed OpenAlex works for the reference corpus.')
    parser.add_argument('--source', type = Path, default = SOURCE_PATH)
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    parser.add_argument('--last-date', default = LAST_DATE)
    arguments = parser.parse_args()
    clean(arguments.source, arguments.output, arguments.last_date)
