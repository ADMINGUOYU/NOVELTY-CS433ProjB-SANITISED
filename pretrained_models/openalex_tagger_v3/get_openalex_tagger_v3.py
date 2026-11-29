# file: get_openalex_tagger_v3.py
# Download all OpenAlex concept tagger V3 assets from the official public bucket
# run with `python -m pretrained_models.openalex_tagger_v3.get_openalex_tagger_v3`

# import for type hinting
from __future__ import annotations

# [SETUP] ====================================
OUTPUT_PATH = './data/openalex_tagger_v3/original'
BUCKET_URL = 'https://openalex-public-models.s3.amazonaws.com'
MODEL_PREFIX = 'openalex-concept-tagger-model-files/V3/'
# ============================================

# import libraries
import argparse
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET
from utility.logging import log


# [Function] Download every file under the V3 prefix
def download(output: Path) -> None:
    # List the public bucket directly; no manifest or AWS credentials are needed.
    output = output.resolve()
    output.mkdir(parents = True, exist_ok = True)
    namespace = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    parameters = {'list-type': '2', 'prefix': MODEL_PREFIX}
    count = 0
    while True:
        with urlopen(f'{BUCKET_URL}/?{urlencode(parameters)}', timeout = 60) as response:
            listing = ET.fromstring(response.read())

        # Preserve the upstream folder layout and stream each file to limit memory use.
        for item in listing.findall('s:Contents', namespace):
            key = item.findtext('s:Key', namespaces = namespace)
            if not key or not key.startswith(MODEL_PREFIX) or key.endswith('/'):
                continue
            relative = key[len(MODEL_PREFIX):]
            target = (output / relative).resolve()
            if output not in target.parents:
                raise ValueError(f'Invalid asset path: {relative}')
            target.parent.mkdir(parents = True, exist_ok = True)
            temporary = target.with_suffix(target.suffix + '.tmp')
            log(f'Downloading {relative}.')
            with urlopen(f'{BUCKET_URL}/{quote(key, safe = "/")}', timeout = 60) as response, temporary.open('wb') as stream:
                while block := response.read(1024 * 1024):
                    stream.write(block)
            temporary.replace(target)
            count += 1
            log(f'Downloaded {relative}.')

        # Follow pagination if the public asset listing grows beyond one page.
        if listing.findtext('s:IsTruncated', namespaces = namespace) != 'true':
            break
        token = listing.findtext('s:NextContinuationToken', namespaces = namespace)
        if not token:
            raise RuntimeError('The bucket listing omitted its next page token.')
        parameters['continuation-token'] = token
    if not count:
        raise RuntimeError('No V3 assets were found in the public bucket.')
    log(f'Downloaded {count} V3 files to {output}.')


# Entry point
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Download all OpenAlex concept tagger V3 assets.')
    parser.add_argument('--output', type = Path, default = OUTPUT_PATH)
    arguments = parser.parse_args()
    download(arguments.output)
