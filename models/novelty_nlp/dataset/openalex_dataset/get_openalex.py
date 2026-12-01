# file: get_openalex.py
# Fetch the eight NLP reference venues from OpenAlex with cursor pagination
# run with `python -m models.novelty_nlp.dataset.openalex_dataset.get_openalex`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
# Output and acquisition scope; an empty start includes all earlier recorded years
OUTPUT_PATH = './data/novelty_nlp/openalex_dataset/raw'
START_DATE = ''
END_DATE = '2016-12-31'
SOURCES = {
    'ACL': 'S4393915740',
    'EMNLP': 'S4363608991',
    'NAACL_HLT': 'S4363608774',
    'COLING': 'S4306419219',
    'EACL': 'S4306418011',
    'CoNLL': 'S4306418031',
    'CL': 'S155526855',
    'TACL': 'S2729999759',
}

# API access and request settings
OPENALEX_API_KEY = ''
OPENALEX_EMAIL = ''
PAGE_SIZE = 200
MAX_PAGES = 0
REQUEST_INTERVAL = 0.2
# ============================================

# import libraries
import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from utility.dates import date_string
from utility.logging import log


# [Function] Download each source without replacing previous raw data
def download(output: Path, start: str = START_DATE, end: str = END_DATE,
             max_pages: int = MAX_PAGES, api_key: str = OPENALEX_API_KEY,
             email: str = OPENALEX_EMAIL, page_size: int = PAGE_SIZE) -> None:
    start = date_string(start) if start else ''
    end = date_string(end)
    if (start and start > end) or max_pages < 0 or not 1 <= page_size <= 200:
        raise ValueError('Invalid date range, page size or page limit.')
    output.mkdir(parents = True, exist_ok = True)
    if list(output.glob('*.jsonl')) or list(output.glob('*.tmp')) or (output / 'acquisition.json').exists():
        raise FileExistsError(f'{output} already contains acquisition files; select a fresh folder.')
    metadata = {'sources': SOURCES, 'start_date': start or None, 'end_date': end,
                'source_filter': 'primary_location.source.id', 'exclude_paratext': True,
                'page_size': page_size, 'max_pages_per_source': max_pages,
                'complete_requested_range': False, 'venues': {}}
    # Record incomplete acquisition before any request; interrupted downloads remain identifiable.
    (output / 'acquisition.json').write_text(json.dumps(metadata, indent = 2) + '\n')
    for code, source in SOURCES.items():
        destination = output / f'{code}.jsonl'
        temporary = destination.with_suffix('.jsonl.tmp')
        cursor, pages, count, expected = '*', 0, 0, None
        visited = set()
        complete = False
        with temporary.open('w', encoding = 'utf-8') as stream:
            while cursor:
                if cursor in visited:
                    raise RuntimeError(f'OpenAlex returned a repeated cursor for {code}.')
                visited.add(cursor)
                filters = [f'primary_location.source.id:{source}', f'to_publication_date:{end}', 'is_paratext:false']
                if start:
                    filters.append(f'from_publication_date:{start}')
                parameters = {'filter': ','.join(filters), 'per-page': page_size, 'cursor': cursor}
                if api_key:
                    parameters['api_key'] = api_key
                if email:
                    parameters['mailto'] = email
                request = Request('https://api.openalex.org/works?' + urlencode(parameters),
                                  headers = {'User-Agent': 'NoveltyNLP/0.1'})
                # Retry transient service failures without printing URLs containing credentials.
                for attempt in range(5):
                    try:
                        with urlopen(request, timeout = 60) as response:
                            payload = json.load(response)
                        break
                    except HTTPError as error:
                        if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                            raise RuntimeError(f'OpenAlex returned HTTP {error.code} for {code}; check API access.') from None
                        time.sleep(min(2 ** attempt, 16))
                    except (URLError, TimeoutError):
                        if attempt == 4:
                            raise RuntimeError(f'OpenAlex could not be reached for {code}.') from None
                        time.sleep(2 ** attempt)
                if expected is None:
                    expected = int(payload['meta']['count'])
                works = payload['results']
                for work in works:
                    work['_venue_code'] = code
                    work['_requested_source_id'] = source
                    stream.write(json.dumps(work, ensure_ascii = True) + '\n')
                pages += 1
                count += len(works)
                log(f'{code}: {count} of approximately {expected} public works received.')
                next_cursor = payload['meta'].get('next_cursor')
                if not works or not next_cursor:
                    complete = count >= expected
                    if not complete:
                        raise RuntimeError(f'{code} ended before its advertised record count.')
                    break
                if max_pages and pages >= max_pages:
                    complete = count >= expected
                    break
                cursor = next_cursor
                time.sleep(REQUEST_INTERVAL)
        temporary.replace(destination)
        metadata['venues'][code] = {'records': count, 'advertised_records': expected,
                                    'pages': pages, 'complete': complete}
        (output / 'acquisition.json').write_text(json.dumps(metadata, indent = 2) + '\n')
    metadata['complete_requested_range'] = all(item['complete'] for item in metadata['venues'].values())
    (output / 'acquisition.json').write_text(json.dumps(metadata, indent = 2) + '\n')
    log(f'Acquisition complete: {output}; full requested scope = {metadata["complete_requested_range"]}.', 'OK')


# [Main] Parse configuration and start acquisition
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Download historical NLP papers from eight OpenAlex venues.')
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    parser.add_argument('--start', default = START_DATE)
    parser.add_argument('--end', default = END_DATE)
    parser.add_argument('--max-pages', type = int, default = MAX_PAGES)
    parser.add_argument('--page-size', type = int, default = PAGE_SIZE)
    parser.add_argument('--api-key', default = OPENALEX_API_KEY)
    parser.add_argument('--email', default = OPENALEX_EMAIL)
    args = parser.parse_args()
    download(args.output, args.start, args.end, args.max_pages, args.api_key, args.email, args.page_size)
