#!/usr/bin/env python3
"""Report the commits that touched the gate, and whether they are signed.

A `Co-Authored-By` trailer is written by whoever writes the commit: it is a
provenance *claim*, not proof. Nothing in the repository can make it proof.
What it can do is make the claim auditable and make the gate's history
traceable, so a reviewer looking at "who changed the lints?" gets the list
rather than a `git log --all | grep`.

This script lists the commits that changed the gate's own files (the Makefile,
the pattern audit, the Cargo lint table, CI, the hooks, the certificate suite
and this tooling) from `--since` to HEAD, with author, date, subject and
signature status. With `--require-signed` an unsigned gate-affecting commit is
a failure, which is the check to run in a job once a signing policy exists.

Usage:
    tools/gate_commits.py                     # HEAD and the last 200 commits
    tools/gate_commits.py --since v1.0
    tools/gate_commits.py --require-signed    # exit 1 on an unsigned gate change
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GATE_PATHS = ('Makefile', 'audit-bad-patterns.sh', 'Cargo.toml', 'Cargo.lock',
              '.github/workflows/', '.githooks/', 'src/verify.rs', 'src/cheat.rs',
              'src/antipattern.rs', 'tools/', 'scripts/')

# git log's %G? codes, spelled out for whoever reads this output.
SIGNATURES = {
    'G': 'signed, trust good', 'B': 'signed, trust bad', 'U': 'signed, trust undefined',
    'X': 'signed, expired', 'Y': 'signed, expired key', 'R': 'signed, revoked key',
    'E': 'cannot check the signature', 'N': 'no signature',
}


def run(command):
    return subprocess.run(command, cwd=REPO, capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--since', help='revision to start from (default: the last 200 commits)')
    parser.add_argument('--require-signed', action='store_true',
                        help='fail when a gate-affecting commit is unsigned')
    args = parser.parse_args()
    revision = f'{args.since}..HEAD' if args.since else '-200'
    command = ['git', 'log', revision, '--format=%h|%an|%ad|%G?|%s', '--date=short', '--']
    command.extend(GATE_PATHS)
    proc = run(command)
    if proc.returncode != 0:
        print(proc.stderr.strip(), file=sys.stderr)
        return proc.returncode

    rows = [line.split('|', 4) for line in proc.stdout.splitlines() if line.strip()]
    for sha, author, date, status, subject in reversed(rows):
        meaning = SIGNATURES.get(status, status)
        print(f'{sha} {date} {author:22s} {meaning:26s} {subject}')
    unsigned = [row for row in rows if row[3] == 'N']
    print(f'\n{len(rows)} gate-affecting commit(s); {len(unsigned)} unsigned')
    if args.require_signed and unsigned:
        for sha, _author, _date, _status, subject in unsigned:
            print(f'unsigned gate change: {sha} {subject}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())