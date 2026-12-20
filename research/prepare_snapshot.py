"""Recover the exact public-data snapshot used for the retrospective experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

SNAPSHOT = 'c4da9283a95ef8fe9aeacdb06ac48882abb1e1a0'
ROOT = Path(__file__).resolve().parents[1]


def prepare(destination: Path) -> None:
    settings = json.loads((ROOT / 'research/results/target-comparison/settings.json').read_text())
    destination.mkdir(parents=True, exist_ok=True)
    for name, digest in settings['data_sha256'].items():
        content = subprocess.check_output(['git', '-C', str(ROOT), 'show', f'{SNAPSHOT}:{name}'])
        # The original experiments read a Windows checkout with CRLF line endings.
        # The Git blobs use LF. Preserve the exact bytes recorded in settings.
        if hashlib.sha256(content).hexdigest() != digest:
            content = content.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f'Snapshot checksum mismatch: {name}')
        (destination / name).write_bytes(content)
        print(f'{name}: SHA-256 verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'state/research-snapshot')
    prepare(parser.parse_args().output)
