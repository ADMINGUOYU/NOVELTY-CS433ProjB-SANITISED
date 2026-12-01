# file: get_peerread.py
# Download the NLP papers and original reviews from PeerRead
# run with `python -m models.novelty_nlp.dataset.peerread.get_peerread`

from __future__ import annotations

# [SETUP] ====================================
# Source revision and NLP subsets; the resolved commit is recorded with the data
REPOSITORY = 'allenai/PeerRead'
REVISION = 'master'
SUBSETS = ('acl_2017', 'conll_2016')
OUTPUT_PATH = './data/novelty_nlp/peerread/raw'

# Network settings
REQUEST_TIMEOUT = 60
REQUEST_ATTEMPTS = 5
# ============================================

# import libraries
import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from utility.logging import log


# [Function] Read public upstream files with retries for transient failures
def fetch(url: str) -> bytes:
    for attempt in range(REQUEST_ATTEMPTS):
        try:
            request = Request(url, headers = {'User-Agent': 'NoveltyNLP/0.1'})
            with urlopen(request, timeout = REQUEST_TIMEOUT) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == REQUEST_ATTEMPTS - 1:
                raise
        except (URLError, TimeoutError):
            if attempt == REQUEST_ATTEMPTS - 1:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError('PeerRead download failed.')


# [Function] Preserve upstream paths, licences and a reproducible acquisition record
def download(output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} is not empty; select a fresh folder.')
    commit = json.loads(fetch(f'https://api.github.com/repos/{REPOSITORY}/commits/{REVISION}'))['sha']
    tree = json.loads(fetch(f'https://api.github.com/repos/{REPOSITORY}/git/trees/{commit}?recursive=1'))
    if tree.get('truncated'):
        raise RuntimeError('GitHub returned an incomplete file listing.')
    paths = []
    for entry in tree['tree']:
        path = Path(entry['path'])
        # Only title/abstract/review JSON is needed; PDFs and parsed full texts are excluded.
        selected = (len(path.parts) == 5 and path.parts[0] == 'data'
                    and path.parts[1] in SUBSETS and path.parts[2] in ('train', 'dev', 'test')
                    and path.parts[3] == 'reviews' and path.suffix == '.json')
        licence = (len(path.parts) == 3 and path.parts[0] == 'data'
                   and path.parts[1] in SUBSETS and path.name == 'LICENSE.txt')
        if entry['type'] == 'blob' and (selected or licence or str(path) == 'README.md'):
            paths.append(path)
    for subset in SUBSETS:
        if not any(len(path.parts) == 5 and path.parts[1] == subset for path in paths):
            raise RuntimeError(f'No review files found for {subset}.')
    output.mkdir(parents = True, exist_ok = True)
    metadata = {'repository': REPOSITORY, 'commit': commit, 'subsets': list(SUBSETS),
                'complete': False, 'files': []}
    manifest = output / 'acquisition.json'
    manifest.write_text(json.dumps(metadata, indent = 2) + '\n', encoding = 'utf-8')
    for index, path in enumerate(sorted(paths), start = 1):
        payload = fetch(f'https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{path.as_posix()}')
        if path.suffix == '.json':
            json.loads(payload)
        destination = output / path
        destination.parent.mkdir(parents = True, exist_ok = True)
        temporary = destination.with_suffix(destination.suffix + '.tmp')
        temporary.write_bytes(payload)
        temporary.replace(destination)
        metadata['files'].append(path.as_posix())
        if index % 25 == 0:
            log(f'PeerRead: downloaded {index}/{len(paths)} files.')
    metadata['complete'] = True
    manifest.write_text(json.dumps(metadata, indent = 2) + '\n', encoding = 'utf-8')
    log(f'PeerRead acquisition complete: {len(paths)} files in {output}.', 'OK')


# [Main] Start acquisition
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Download ACL 2017 and CoNLL 2016 PeerRead reviews.')
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    args = parser.parse_args()
    download(args.output)
