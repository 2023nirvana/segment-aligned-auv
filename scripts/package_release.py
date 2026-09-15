"""Build a small, allowlisted ZIP; exclude all runs, caches and checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOP_FILES = {'README.md', 'README_CN.md', 'REPRODUCING.md', 'EVIDENCE_MAP.md',
             'LICENSE-NOTICE.md', 'CITATION.cff', 'VALIDATION.md',
             'requirements.txt', 'requirements-train.txt', '.gitignore'}
FOLDERS = {'core', 'research', 'scripts', 'tests', 'artifacts', 'configs'}
SUFFIXES = {'.py', '.csv', '.json', '.xlsx', '.md', '.txt'}


def release_files():
    selected = []
    for p in sorted(ROOT.rglob('*')):
        if p.is_symlink():
            raise ValueError(f'Release must not contain symlinks: {p}')
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in {'__pycache__', '.git', 'outputs', 'runs', '.venv'} for part in rel.parts):
            continue
        if rel.parts[:2] == ('research', 'data'):
            continue
        if (len(rel.parts) == 1 and p.name in TOP_FILES) or (rel.parts[0] in FOLDERS and p.suffix in SUFFIXES):
            if p.stat().st_size > 10_000_000:
                raise ValueError(f'Unexpected large release file: {rel}')
            selected.append(p)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-manifest', action='store_true', help='Explicitly accept current local source/data hashes')
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'segment-aligned-auv-v0.1.0.zip')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    manifest_path = ROOT / 'MANIFEST.json'
    manifest = json.loads(manifest_path.read_text())
    selected = release_files()
    previous = {item['path']: item for item in manifest['files']}
    if args.refresh_manifest:
        records = []
        for p in selected:
            rel = p.relative_to(ROOT).as_posix()
            old = previous.get(rel, {})
            records.append({**old, 'path': rel, 'bytes': p.stat().st_size,
                            'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
        manifest['files'] = records
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    else:
        if {p.relative_to(ROOT).as_posix() for p in selected} != set(previous):
            raise ValueError('Release inventory changed; review before explicitly refreshing the manifest')
        for p in selected:
            if hashlib.sha256(p.read_bytes()).hexdigest() != previous[p.relative_to(ROOT).as_posix()]['sha256']:
                raise ValueError(f'Checksum mismatch: {p}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for p in [*selected, manifest_path]:
            info = zipfile.ZipInfo('segment-aligned-auv/' + p.relative_to(ROOT).as_posix(), (2026, 9, 15, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, p.read_bytes(), compresslevel=9)
    with zipfile.ZipFile(args.output) as archive:
        assert archive.testzip() is None
    print(f'{len(selected)+1} files; {args.output.stat().st_size / 1_000_000:.2f} MB compressed')
    print('SHA256:', hashlib.sha256(args.output.read_bytes()).hexdigest())
    print(args.output)


if __name__ == '__main__':
    main()
