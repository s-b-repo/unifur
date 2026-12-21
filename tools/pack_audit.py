#!/usr/bin/env python3
"""State a data pack's EOS and split-overlap counts, and exit on the rule.

The trainer teaches every byte of a row, including the end-of-sequence marker
that ends a document. A pack that puts `eos` on a mid-file chunk teaches the
model to stop in the middle of a file; a pack whose validation rows are copies
of its training rows scores itself on rows it has already seen. Both are
properties of the pack, and neither is visible in a run record.

This tool restates them from the pack itself:

* EOS: how many rows end their file (`eos: true`) and how many mid-file chunks
  carry no marker, which is the correct arrangement;
* split overlap: for every validation row, the share of its 4-line shingles
  (lines over 20 characters, the pack's own screen) that appear in the same
  language's train split, at three thresholds -- 50%, 25% and 10% -- plus exact
  duplicates and rows too short to compare.

Usage:
    tools/pack_audit.py PACK_DIR                 # print the counts as JSON
    tools/pack_audit.py PACK_DIR --strict       # exit 1 on any row at/over 50%
    tools/pack_audit.py PACK_DIR --out audit.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

SHINGLE_LINES = 4
SHINGLE_MIN_CHARS = 20


def shingles(row):
    """4-line shingles of the row's long lines, as in the pack's own screen."""
    lines = [line.strip() for line in (row.get('completion') or '').splitlines()
             if len(line.strip()) > SHINGLE_MIN_CHARS]
    return {hash(tuple(lines[i:i + SHINGLE_LINES])) for i in range(max(0, len(lines) - SHINGLE_LINES + 1))}


def rows_of(path):
    with Path(path).open(errors='replace') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def audit(pack, strict_threshold=0.5):
    train, train_shingles = 0, collections.defaultdict(set)
    eos_train, eos_validation = collections.Counter(), collections.Counter()
    train_mid_false = validation_mid_false = 0
    for row in rows_of(Path(pack) / 'train.jsonl'):
        train += 1
        eos_train[row.get('eos', 'absent')] += 1
        if row.get('chunk', 0) + 1 != row.get('chunks', 0) and row.get('eos') is False:
            train_mid_false += 1
        train_shingles[row.get('language', '?')].update(shingles(row))

    validation = exact = leaked = leaked_25 = leaked_10 = no_shingles = 0
    for row in rows_of(Path(pack) / 'validation.jsonl'):
        validation += 1
        eos_validation[row.get('eos', 'absent')] += 1
        if row.get('chunk', 0) + 1 != row.get('chunks', 0) and row.get('eos') is False:
            validation_mid_false += 1
        found = shingles(row)
        if not found:
            no_shingles += 1
            continue
        shared = len(found & train_shingles.get(row.get('language', '?'), set()))
        share = shared / len(found)
        exact += share == 1.0
        leaked += share >= strict_threshold
        leaked_25 += share >= 0.25
        leaked_10 += share >= 0.1

    manifest = json.loads((Path(pack) / 'manifest.json').read_text())
    digests = {
        name: hashlib.sha256((Path(pack) / name).read_bytes()).hexdigest()
        for name in ('train.jsonl', 'validation.jsonl')
        if (Path(pack) / name).is_file()
    }
    recorded = manifest.get('files', {})
    return {
        'pack': str(pack),
        'train_rows': train,
        'validation_rows': validation,
        'train_eos': {str(key): value for key, value in eos_train.items()},
        'validation_eos': {str(key): value for key, value in eos_validation.items()},
        'train_mid_file_eos_false': train_mid_false,
        'validation_mid_file_eos_false': validation_mid_false,
        'validation_comparable_rows': validation - no_shingles,
        'validation_rows_without_shingles': no_shingles,
        'validation_exact_duplicates': exact,
        'validation_leak_50pct': leaked,
        'validation_leak_25pct': leaked_25,
        'validation_leak_10pct': leaked_10,
        'split_rule': manifest.get('chunking', {}).get('split_rule'),
        'digests_match_manifest': {
            name: digests.get(name) == recorded.get(name, {}).get('sha256')
            for name in ('train.jsonl', 'validation.jsonl')
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pack', type=Path, help='pack directory with train.jsonl, validation.jsonl and manifest.json')
    parser.add_argument('--strict', action='store_true',
                        help='exit 1 when a validation row shares 50%% or more of its shingles with train')
    parser.add_argument('--out', type=Path, help='write the JSON here as well as printing it')
    args = parser.parse_args()
    report = audit(args.pack)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out:
        args.out.write_text(text + '\n', encoding='utf-8')
    if args.strict and report['validation_leak_50pct']:
        print(f"pack audit: {report['validation_leak_50pct']} validation rows share 50% or more of "
              "their shingles with this language's train split", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())