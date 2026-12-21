#!/usr/bin/env python3
"""Run the gate and record what it actually measured.

`make gate` is the contract: format, anti-cheat, clippy, the full test suite,
the pattern audit, the docs and the certificate suite. Until now a green gate
left nothing behind except a scrollback, so the counts AGENTS.md claims could
not be checked against the run that produced them, and a stale release binary
could pass a certificate suite it was never rebuilt for.

This script runs exactly the targets CI runs, one at a time, keeps each log in
`build/gate/`, and writes `build/gate.json`:

* the commit, branch, dirty state and the source digest the gate ran on;
* each target's exit code and duration, and the counts its log carries
  (library, binary, integration, resume and example tests; certificates);
* the release binary's digest, mtime and the git revision embedded in it, so a
  stale `target/release/dblocks` is visible as one rather than as a mystery.

Exit status: the first failing target's, or 1 when the release binary does not
match the commit the gate ran on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / 'build'
LOGS = BUILD / 'gate'

# The gate's steps, in the order CI runs them. `make gate` used to be these
# targets as dependencies; running them here keeps one definition of the order
# while adding the record.
STEPS = ('fmt-check', 'anti-cheat', 'lint-strict', 'test', 'audit', 'doc', 'verify')

GATE_FILES = (
    'Makefile', 'audit-bad-patterns.sh', 'Cargo.toml', 'Cargo.lock',
    '.github/workflows/', '.githooks/', 'tools/gate_record.py', 'scripts/',
)
SOURCE_KEYS = ('passed', 'count')
TESTS_RE = re.compile(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored')
CERTS_RE = re.compile(r'^(\d+) / (\d+) certificates passed', re.M)
REVISION_RE = re.compile(r'^git ([0-9a-f]{40})(?:-dirty)?$', re.M)


def run(command, cwd=REPO):
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True)


def git(*args):
    return run(['git', *args])


def source_digest():
    """sha256 over sorted relative paths of src, examples, Cargo files."""
    paths = sorted(
        str(path.relative_to(REPO))
        for root in ('src', 'examples')
        for path in (REPO / root).rglob('*')
        if path.is_file()
    )
    for name in ('Cargo.toml', 'Cargo.lock', 'build.rs'):
        if (REPO / name).is_file():
            paths.append(name)
    digest = hashlib.sha256()
    for relative in paths:
        digest.update(relative.encode())
        digest.update(b'\0')
        data = (REPO / relative).read_bytes()
        digest.update(len(data).to_bytes(8, 'little'))
        digest.update(data)
    return {'sha256': digest.hexdigest(), 'files': len(paths)}


def count_tests(logs):
    """Per-target test counts from the logs cargo printed."""
    counts = {}
    for name, text in logs.items():
        results = TESTS_RE.findall(text)
        if results:
            passed = sum(int(rows[0]) for rows in results)
            ignored = sum(int(rows[2]) for rows in results)
            counts[name] = {'passed': passed, 'ignored': ignored}
    return counts


def embedded_revision():
    """The git revision the release binary was built from, if it carries one."""
    binary = REPO / 'target' / 'release' / 'dblocks'
    if not binary.is_file():
        return None
    found = run([str(binary), '--version'])
    if found.returncode != 0:
        return None
    match = REVISION_RE.search(found.stdout)
    return match.group(1) if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=BUILD / 'gate.json')
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)

    head = git('rev-parse', 'HEAD').stdout.strip()
    branch = git('rev-parse', '--abbrev-ref', 'HEAD').stdout.strip()
    dirty = bool(git('status', '--porcelain').stdout.strip())
    digest = source_digest()

    logs, steps = {}, []
    for name in STEPS:
        started = time.monotonic()
        proc = run(['make', name])
        seconds = round(time.monotonic() - started, 3)
        text = proc.stdout + proc.stderr
        # Re-create the log dir at every step: a long step (anti-cheat, test)
        # gives other processes ample time to delete build/gate/, and losing
        # the run at the log write wastes the whole gate.
        LOGS.mkdir(parents=True, exist_ok=True)
        (LOGS / f'{name}.log').write_text(text, encoding='utf-8', errors='replace')
        logs[name] = text
        steps.append({'target': name, 'returncode': proc.returncode, 'secs': seconds})
        print(f'gate: {name} -> rc={proc.returncode} in {seconds:.1f}s')
        if proc.returncode != 0:
            print(text[-4000:], file=sys.stderr)
            break

    tests = count_tests(logs)
    certificates = None
    if 'verify' in logs:
        match = CERTS_RE.search(logs['verify'])
        if match:
            certificates = {'passed': int(match.group(1)), 'total': int(match.group(2))}

    binary = REPO / 'target' / 'release' / 'dblocks'
    revision = embedded_revision()
    stale = revision is not None and revision != head
    record = {
        'schema': 'gate/1',
        'gate': 'green' if all(step['returncode'] == 0 for step in steps) and len(steps) == len(STEPS)
                else 'failed',
        'at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'git': {'commit': head, 'branch': branch, 'dirty': dirty},
        'source_digest': digest,
        'steps': steps,
        'tests': tests,
        'certificates': certificates,
        'release_binary': {
            'path': str(binary),
            'sha256': hashlib.sha256(binary.read_bytes()).hexdigest() if binary.is_file() else None,
            'built_unix': int(binary.stat().st_mtime) if binary.is_file() else None,
            'embedded_git_revision': revision,
            'matches_commit': not stale,
        },
        'artifacts': {'gate_files': GATE_FILES, 'log_dir': str(LOGS)},
    }
    digest_file = args.out
    digest_file.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({key: record[key] for key in ('gate', 'tests', 'certificates')}, indent=2))
    print(f'gate record: {digest_file}')
    if record['gate'] != 'green':
        failed = next(step['target'] for step in steps if step['returncode'] != 0)
        print(f'gate: {failed} failed', file=sys.stderr)
        return 1
    if stale:
        print(
            f'gate: the release binary was built from {revision}, not {head}; '
            'rebuild before trusting its certificates',
            file=sys.stderr,
        )
        return 1
    print('gate: green.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
