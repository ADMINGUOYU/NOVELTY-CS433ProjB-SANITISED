# file: fill_crossref.py
# Fill abstracts that OpenAlex lacks from Crossref (looked up by DOI), before filtering
# run with `python -m models.novelty_nlp.dataset.openalex_dataset.fill_crossref`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
# Input, output and response cache
SOURCE_PATH = './data/novelty_nlp/openalex_dataset/works.csv'
OUTPUT_PATH = './data/novelty_nlp/openalex_dataset/works_filled.csv'
CACHE_PATH = './data/novelty_nlp/openalex_dataset/crossref_cache.jsonl'   # one Crossref answer per DOI; reruns skip these

# Historical scope and request settings
LAST_DATE = '2016-12-31'
WORKERS = 4                     # parallel requests; Crossref asks for moderate use
CROSSREF_EMAIL = ''             # optional: puts requests in Crossref's "polite" pool
# ============================================

# import libraries
import argparse
import csv
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from models.novelty_nlp.dataset.dataset import CSVDataset
from models.novelty_nlp.dataset.openalex_dataset.clean_openalex import check, clean_text
from utility.logging import log
from utility.dates import date_string


# Function (crossref_date) - Crossref date parts [[2017, 3, 14]] -> '2017-03-14' (or '2017-03', '2017')
def crossref_date(message: dict, key: str) -> str | None:
    parts = [part for part in ((message.get(key) or {}).get('date-parts') or [[]])[0] if part]
    return '-'.join(f'{part:02d}' if index else str(part) for index, part in enumerate(parts)) or None


# Function (fetch) - look up one DOI; never raises, the status says what happened
def fetch(doi: str, email: str = CROSSREF_EMAIL) -> dict:
    url = 'https://api.crossref.org/works/' + quote(doi, safe = '') + (f'?mailto={quote(email)}' if email else '')
    request = Request(url, headers = {'User-Agent': 'NoveltyResearch/0.1'})
    # retry loop (5 attempts, exponential backoff)
    for attempt in range(5):
        try:
            with urlopen(request, timeout = 60) as response:
                message = json.load(response)['message']
            break
        except HTTPError as error:
            if error.code == 404:
                return {'doi': doi, 'status': 'not_found'}
            if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                return {'doi': doi, 'status': f'http_{error.code}'}
            time.sleep(min(2 ** attempt, 16))
        except (URLError, TimeoutError):
            if attempt == 4:
                return {'doi': doi, 'status': 'unreachable'}
            time.sleep(2 ** attempt)
    return {'doi': doi, 'status': 'ok', 'abstract': message.get('abstract', ''),
            'published_online': crossref_date(message, 'published-online'),
            'published_print': crossref_date(message, 'published-print')}


# Function (jats_to_text) - Crossref abstracts are JATS XML; drop the "Abstract" heading, then clean
def jats_to_text(abstract: str) -> str:
    text = re.sub(r'<(?:jats:)?title\b[^>]*>.*?</(?:jats:)?title>', ' ', abstract or '', flags = re.S | re.I)
    text = clean_text(text)
    return re.sub(r'^Abstract[:.]?\s+', '', text)


# Function (fill) - copy works.csv, filling abstracts that clean() would otherwise drop
def fill(source: Path, output: Path, cache: Path = Path(CACHE_PATH), last_date: str = LAST_DATE,
         workers: int = WORKERS, email: str = CROSSREF_EMAIL) -> None:
    # Validate output and acquisition settings before accessing Crossref
    last_date = date_string(last_date)
    if workers < 1:
        raise ValueError('Crossref worker count must be positive.')
    if not source.is_file():
        raise FileNotFoundError(f'{source} not found; run process_openalex first.')
    if output.exists():
        raise FileExistsError(output)

    output.parent.mkdir(parents = True, exist_ok = True)

    # 1. Papers that clean() would drop only for a missing abstract, and that have a DOI
    wanted = {}
    for row in CSVDataset(source):
        work = json.loads(row['source_json'])
        row['title'] = clean_text(row['title'], abstract = False)
        row['abstract'] = clean_text(row['abstract'])
        doi = row.get('doi', '').strip().lower()
        if doi and row['publication_date'] <= last_date and check(row, work, last_date) == 'no_abstract':
            wanted[row['openalex_id']] = doi

    # 2. Look up the DOIs that are not in the cache yet (the cache keeps reruns cheap)
    answers = {}
    if cache.is_file():
        with cache.open(encoding = 'utf-8') as stream:
            for line in stream:
                record = json.loads(line)
                answers[record['doi']] = record
    # Retry cached transient failures; successful and missing-DOI answers remain reusable.
    todo = sorted(doi for doi in set(wanted.values())
                  if answers.get(doi, {}).get('status') not in ('ok', 'not_found'))
    log(f'{len(wanted)} works lack only an abstract; {len(todo)} DOIs to look up in Crossref.')
    cache.parent.mkdir(parents = True, exist_ok = True)
    with cache.open('a', encoding = 'utf-8') as stream, ThreadPoolExecutor(workers) as pool:
        for count, record in enumerate(pool.map(lambda doi: fetch(doi, email), todo), start = 1):
            answers[record['doi']] = record
            stream.write(json.dumps(record, ensure_ascii = True) + '\n')
            if count % 250 == 0:
                log(f'Crossref: {count} of {len(todo)} looked up.')

    # 3. Stream a copy of works.csv with the abstracts filled in, then move it into place
    with source.open(encoding = 'utf-8-sig', newline = '') as stream:
        fieldnames = next(csv.reader(stream))
    temporary = output.with_suffix('.csv.tmp')
    filled = []
    with temporary.open('w', encoding = 'utf-8', newline = '') as stream:
        writer = csv.DictWriter(stream, fieldnames = fieldnames)
        writer.writeheader()
        for row in CSVDataset(source):
            doi = wanted.get(row['openalex_id'])
            text = jats_to_text(answers.get(doi, {}).get('abstract', '')) if doi else ''
            if text:
                row['abstract'] = text
                row['abstract_source'] = 'crossref'
                filled.append([row['openalex_id'], doi])
            writer.writerow(row)
    temporary.replace(output)

    # 4. Keep the counts and the list of filled papers alongside the CSV
    status = Counter(answers[doi]['status'] for doi in set(wanted.values()) if doi in answers)
    with_abstract = sum(1 for doi in set(wanted.values()) if answers.get(doi, {}).get('abstract'))
    summary = {'source': source.name, 'last_date': last_date, 'missing_abstract_with_doi': len(wanted),
               'crossref_status': dict(status), 'crossref_has_abstract': with_abstract, 'filled_records': len(filled)}
    metadata = source.with_suffix('.meta.json')
    provenance = json.loads(metadata.read_text()) if metadata.is_file() else {'complete_requested_range': None}
    provenance['crossref'] = summary
    output.with_suffix('.meta.json').write_text(json.dumps(provenance, indent = 2) + '\n')
    with output.with_suffix('.filled.csv').open('w', encoding = 'utf-8', newline = '') as stream:
        writer = csv.writer(stream)
        writer.writerow(['openalex_id', 'doi'])
        writer.writerows(filled)
    log(f'Filled {len(filled)} of {len(wanted)} missing abstracts from Crossref at {output}.', 'OK')


# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Fill missing OpenAlex abstracts from Crossref.')
    parser.add_argument('--source', type = Path, default = SOURCE_PATH)
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    parser.add_argument('--cache', type = Path, default = CACHE_PATH)
    parser.add_argument('--last-date', default = LAST_DATE)
    parser.add_argument('--workers', type = int, default = WORKERS)
    parser.add_argument('--email', default = CROSSREF_EMAIL)
    arguments = parser.parse_args()
    fill(arguments.source, arguments.output, arguments.cache, arguments.last_date, arguments.workers, arguments.email)
