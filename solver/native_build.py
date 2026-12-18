"""Build the optional local C++ search kernel. No downloads or installers."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(sorted(p for p in (ROOT / 'solver/native').glob('*') if p.suffix in ('.cpp', '.hpp')))
BUILD = ROOT / 'runtime/native'


def source_id():
    h = hashlib.sha256()
    h.update(f'v1:{sys.platform}:{platform.machine()}:{struct.calcsize("P")}'.encode())
    for p in (*SOURCES, Path(__file__)):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def target():
    return BUILD / ('search_' + source_id() + ('.dll' if os.name == 'nt' else '.so'))


def verify(binary):
    meta = binary.with_suffix('.json')
    if not SOURCES or not binary.is_file() or not meta.is_file():
        return False
    try:
        record = json.loads(meta.read_text(encoding='utf8'))
        return (record['source_id'] == source_id() and
                record['sha256'] == hashlib.sha256(binary.read_bytes()).hexdigest())
    except (KeyError, TypeError, ValueError, OSError):
        return False


def build(force=False, compiler=None):
    binary = target()
    if not force and verify(binary):
        return binary
    compiler = compiler or shutil.which('g++') or shutil.which('clang++')
    if not compiler:
        raise SystemExit('Optional C++17 compiler unavailable. Python mode is still usable.')
    BUILD.mkdir(parents=True, exist_ok=True)
    temp = binary.with_name('tmp_' + uuid.uuid4().hex + binary.suffix)
    args = ['-std=c++17', '-O3', '-DNDEBUG', '-ffp-contract=off', '-Wall', '-Wextra',
            '-shared', 'solver/native/kernel.cpp', '-o', temp.relative_to(ROOT).as_posix()]
    args += ['-static'] if os.name == 'nt' else ['-fPIC', '-fvisibility=hidden', '-pthread']
    try:
        subprocess.run([compiler, *args], cwd=ROOT, check=True)
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        os.replace(temp, binary)
        info = dict(source_id=source_id(), sha256=digest, flags=args[:args.index('-o')] + args[args.index('-o')+2:],
                    compiler=subprocess.check_output([compiler, '--version'], errors='replace').splitlines()[0])
        binary.with_suffix('.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    finally:
        temp.unlink(missing_ok=True)
    return binary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--force', action='store_true')
    p.add_argument('--compiler')
    args = p.parse_args()
    print(build(args.force, args.compiler))
