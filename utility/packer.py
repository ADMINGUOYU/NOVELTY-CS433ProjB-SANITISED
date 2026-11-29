# file: packer.py
# Caller-directed file copying and portable bundle integrity checks
# to check packed bundle, run `python -m utility.packer`
# NOTE: other packing functions are NOT meant to be run directly

# import for type hinting
from __future__ import annotations

# import libraries
import hashlib
import json
import shutil
from pathlib import Path


def copy_paths(pairs: list[tuple[Path, Path]]) -> None:
    """
    Copy caller-selected files or directories without retaining external symlinks.
    """
    for source, destination in pairs:
        source, destination = Path(source).resolve(), Path(destination).resolve()
        if not source.exists():
            raise FileNotFoundError(source)
        if source == destination or source in destination.parents:
            raise ValueError('Cannot copy a path into itself.')
        destination.parent.mkdir(parents = True, exist_ok = True)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok = True,
                            ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.venv', '.git'))
        else:
            shutil.copy2(source, destination)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(root: Path) -> None:
    # Hash only immutable packaged files; future local environments/results are not part of this inventory.
    files = {str(path.relative_to(root)): file_digest(path)
             for path in sorted(root.rglob('*')) if path.is_file() and path.name != 'bundle_manifest.json'}
    (root / 'bundle_manifest.json').write_text(json.dumps({'format': 1, 'sha256': files}, indent = 2) + '\n')


def verify_manifest(root: Path) -> None:
    manifest = json.loads((root / 'bundle_manifest.json').read_text())
    for name, digest in manifest['sha256'].items():
        path = (root / name).resolve()
        if root.resolve() not in path.parents or not path.is_file() or file_digest(path) != digest:
            raise ValueError(f'Bundle verification failed: {name}')


# [Main] - verify a copied run bundle
# Entry point
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description = 'Verify a copied run bundle.')
    parser.add_argument('--verify', type = Path, required = True)
    verify_manifest(parser.parse_args().verify)
    print('Bundle checksums verified.')
