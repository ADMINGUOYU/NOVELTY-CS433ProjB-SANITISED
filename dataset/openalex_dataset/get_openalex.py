# file: get_openalex.py
# Fetch the six reference journals from OpenAlex with cursor pagination.
# run with `python -m dataset.openalex_dataset.get_openalex`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
OUTPUT_PATH = './data/openalex_dataset/raw'
START_DATE = '1995-01-01'
END_DATE = '2025-12-31'
SOURCES = {'AMJ': 'S117778295', 'AMR': 'S46763546', 'MS': 'S33323087',
           'ASQ': 'S143668711', 'OS': 'S206124708', 'SMJ': 'S102949365'}
# [IMPORTANT] configure API keys here !!! (or use argument parser)
OPENALEX_API_KEY = ""
OPENALEX_EMAIL = ""
# ============================================

# import libraries
import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError
from utility.dates import date_string
from utility.logging import log


# Function (download) - fetch OpenAlex works for each journal
def download(output: Path,
             start: str,
             end: str,
             max_pages: int = 0,
             openalex_api: dict[str, str] = {'api_key': OPENALEX_API_KEY, 'mailto': OPENALEX_EMAIL}
    ) -> None:
    
    # error checking
    start, end = date_string(start), date_string(end)
    if start > end or max_pages < 0:
        raise ValueError('Invalid date range or page limit.')
    
    # make output directory
    output.mkdir(parents = True, exist_ok = True)

    # fetch EACH from SOURCES
    for journal, source in SOURCES.items():
        # resolve destination and check for existing file
        destination = output / f'{journal}.jsonl'
        if destination.exists():
            raise FileExistsError(f'{destination} already exists; select a fresh output folder.')
        # create temporary file for atomic write
        temporary = destination.with_suffix('.jsonl.tmp')
        cursor, pages, count = '*', 0, 0
        with temporary.open('w', encoding = 'utf-8') as stream:
            while cursor:
                # parameters: filter by source, date range, and paratext; 200 works per page; cursor for pagination
                parameters = {'filter': f'primary_location.source.id:{source},from_publication_date:{start},'
                              f'to_publication_date:{end},is_paratext:false', 'per-page': 200, 'cursor': cursor}
                # read API KEY and EMAIL
                parameters['api_key'] = openalex_api['api_key']
                parameters['mailto'] = openalex_api['mailto']
                # construct request
                request = Request('https://api.openalex.org/works?' + urlencode(parameters),
                                  headers = {'User-Agent': 'NoveltyResearch/0.1'})
                # retry loop (5 attempts, exponential backoff)
                # request for data
                for attempt in range(5):
                    try:
                        with urlopen(request, timeout = 60) as response:
                            payload = json.load(response)
                        break
                    except HTTPError as error:
                        if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                            raise RuntimeError(f'OpenAlex returned HTTP {error.code}; check API credentials/access.') from None
                        time.sleep(min(2 ** attempt, 16))
                    except URLError:
                        if attempt == 4:
                            raise RuntimeError('OpenAlex could not be reached after five attempts.') from None
                        time.sleep(2 ** attempt)
                # process results
                works = payload['results']
                for work in works:
                    work['_journal_code'] = journal
                    stream.write(json.dumps(work, ensure_ascii = True) + '\n')
                count += len(works)
                pages += 1
                log(f'{journal}: {count} public works received.')
                # check for next cursor and page limit
                next_cursor = payload.get('meta', {}).get('next_cursor')
                if not works or (max_pages and pages >= max_pages):
                    break
                if next_cursor == cursor:
                    raise RuntimeError('OpenAlex returned a repeated cursor.')
                cursor = next_cursor
                # wait a moment to avoid rate limiting
                time.sleep(0.2)
        # atomic write: move temporary file to final destination
        temporary.replace(destination)
    # The page limit is recorded so a smoke sample cannot be mistaken for the full corpus.
    metadata = {'sources': SOURCES, 'start_date': start, 'end_date': end, 'max_pages_per_source': max_pages,
                'complete_requested_range': max_pages == 0}
    (output / 'acquisition.json').write_text(json.dumps(metadata, indent = 2) + '\n')


# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description = 'OpenAlex dataset downloader'
    )
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    parser.add_argument('--start', default = START_DATE)
    parser.add_argument('--end', default = END_DATE)
    parser.add_argument('--max-pages', type = int, default = 0)
    parser.add_argument('--api-key', default = OPENALEX_API_KEY)
    parser.add_argument('--email', default = OPENALEX_EMAIL)
    arguments = parser.parse_args()
    download(
        arguments.output,
        arguments.start,
        arguments.end,
        arguments.max_pages,
        {'api_key': arguments.api_key, 'mailto': arguments.email}
    )
