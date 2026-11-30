# file: packer.py
# Portable run packaging, dependency wheels and bundle integrity checks
# to check packed bundle, run `python -m utility.packer`
# NOTE: other packing functions are NOT meant to be run directly

# import for type hinting
from __future__ import annotations

# import libraries
import hashlib
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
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


# [Function] Pack files into a run folder using a consistent project layout
def pack_run(run_dir: str | Path,
             files: Sequence[str | Path] | str | Path,
             project_root: str | Path | None = None,
             remap: dict[str, str | Path] | None = None,
             optional_files: Sequence[str | Path] = (),
             preserve_paths: bool = True
    ) -> None:
    """
    Copy a path list or file-list manifest into a run folder.

    Paths are relative to project_root, which defaults to this utility's project.
    A string or Path in files names a manifest with one project path per line.
    Remap keys are destination paths inside the run; values are source paths.
    Optional files are copied only when present. Set preserve_paths to False
    to use basenames for listed files; explicit remap destinations are unchanged.
    """
    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[1]
    destination_root = Path(run_dir).resolve()
    if isinstance(files, (str, Path)):
        manifest = root / files
        files = [line.strip() for line in manifest.read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith('#')]

    # Resolve the complete plan before copying, including destination collisions.
    entries = []
    for name, optional in [(name, False) for name in files] + [(name, True) for name in optional_files]:
        relative = Path(name)
        source = (root / relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or root not in source.parents:
            raise ValueError(f'Listed package paths must be inside the project: {name}')
        if optional and not source.exists():
            continue
        entries.append((source, relative if preserve_paths else Path(relative.name)))
    for destination, name in (remap or {}).items():
        entries.append(((root / name).resolve(), Path(destination)))
    pairs = []
    destinations = set()
    for source, relative in entries:
        destination = (destination_root / relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or destination_root not in destination.parents:
            raise ValueError(f'Package destination must be inside the run folder: {relative}')
        if destination in destinations or any(parent in destinations for parent in destination.parents) or any(destination in other.parents for other in destinations):
            raise ValueError(f'Overlapping package destination: {relative}')
        if not source.exists():
            raise FileNotFoundError(source)
        if source == destination or source in destination.parents:
            raise ValueError('Cannot copy a path into itself.')
        destinations.add(destination)
        pairs.append((source, destination))
    copy_paths(pairs)


# [Function] Download binary dependencies for a portable run
def build_wheelhouse(run_dir: str | Path,
                     requirements: str | Path,
                     source: str | Path | None = None,
                     target: dict[str, str | None] | None = None,
                     project_root: str | Path | None = None
    ) -> Path:
    """
    Download wheels using a requirements path relative to the packed run.

    An explicit source, or the project's existing wheelhouse, enables offline
    downloads. Target keys are platform, python_version, implementation and abi.
    """
    root = Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[1]
    run = Path(run_dir).resolve()
    requirements_path = (run / requirements).resolve()
    if run not in requirements_path.parents or not requirements_path.is_file():
        raise ValueError('Requirements must name a file inside the packed run.')
    target = target or {}
    allowed = {'platform', 'python_version', 'implementation', 'abi'}
    if set(target) - allowed:
        raise ValueError('Unknown wheel target options: ' + ', '.join(sorted(set(target) - allowed)))
    available = Path(source).resolve() if source is not None else root / 'wheelhouse'
    if source is not None and not available.is_dir():
        raise FileNotFoundError(available)
    wheelhouse = run / 'wheelhouse'
    wheelhouse.mkdir(parents = True, exist_ok = True)
    command = [sys.executable, '-m', 'pip', 'download', '--only-binary=:all:',
               '--dest', str(wheelhouse), '-r', str(requirements_path)]
    if available.is_dir():
        command += ['--no-index', '--find-links', str(available)]
    for option, value in target.items():
        if value:
            command += ['--' + option.replace('_', '-'), value]
    subprocess.run(command, check = True)
    return wheelhouse


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()



# [Function] Select files recursively by extension for a run manifest
# NOTE: a run manifest is a JSON file with a SHA256 digest of each file
#       in the run, used to verify integrity after copying
def files_by_extension(root: str | Path, extension: str) -> list[Path]:
    """
    Return sorted paths relative to root, matching an extension such as '.sh'.
    """
    root = Path(root)
    extension = '.' + extension.lstrip('.')
    # Select files only, including scripts in nested model and utility folders.
    return sorted(path.relative_to(root) for path in root.rglob('*')
                  if path.is_file() and path.suffix == extension)


def write_manifest(root: Path, editable_files: Sequence[str | Path] = ()) -> None:
    # Callers may mark launchers editable so their setup sections can be configured after copying.
    editable = {str(Path(name)) for name in editable_files}
    for name in editable:
        path = (root / name).resolve()
        if Path(name).is_absolute() or root.resolve() not in path.parents or not path.is_file():
            raise ValueError(f'Editable file must exist inside the bundle: {name}')
    files = {str(path.relative_to(root)): file_digest(path)
             for path in sorted(root.rglob('*')) if path.is_file() and path.name != 'bundle_manifest.json'
             and str(path.relative_to(root)) not in editable}
    (root / 'bundle_manifest.json').write_text(json.dumps(
        {'format': 1, 'sha256': files, 'editable_files': sorted(editable)}, indent = 2) + '\n')


def verify_manifest(root: Path) -> None:
    manifest = json.loads((root / 'bundle_manifest.json').read_text())
    for name in manifest.get('editable_files', []):
        path = (root / name).resolve()
        if root.resolve() not in path.parents or not path.is_file():
            raise ValueError(f'Missing editable bundle file: {name}')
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
