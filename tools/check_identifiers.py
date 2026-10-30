"""
Privacy gate: fail if anything that would identify a participant is tracked.

    python tools/check_identifiers.py               # files that would be committed now
    python tools/check_identifiers.py --history     # every blob and message reachable from HEAD

The identifiers themselves never enter the repository. They are read from two
gitignored files:

    configs/subjects.local.json      every registry ``source_id`` and ``study_id``
                                     (pilots included)
    configs/identifiers.local.json   {"identifiers": [...], "allow": [...]}
                                     extra strings (older recording prefixes,
                                     given names) and exact substrings that may
                                     contain one legitimately (the author's name)

WHAT COUNTS AS A HIT
--------------------
- An identifier of four or more characters anywhere, as a word, ignoring case.
- A one-letter one only as a recording name (``x_MI1``).
- A two- or three-letter one quoted, glued to an underscore (``AB_MI1``,
  ``group_AB_CD_LH_RH``) or, if it is all upper case, as a whole word,
  case-sensitive. Short codes do collide with abbreviations
  (an upper-case code can also be a column name or a statistic), so those hits
  need a look; list a reviewed, harmless context under ``allow`` rather than
  weakening the rule.
- An absolute home or interpreter path, an e-mail address, and a recording
  timestamp (``20260603_133002``, ``2026-05-11 04:56``, a ``+0300`` offset).
  Dates alone are fine: decisions in docstrings are dated.
- A notebook with stored outputs or execution counts, which is where real
  identifiers, paths and per-participant numbers hide.

Binary files are skipped and counted, so images still need a look by eye.
"""

import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(ROOT, 'configs')

SELF = 'tools/check_identifiers.py'   # its docstring and patterns describe what it hunts
FIXED_PATTERNS = [
    ('home path', re.compile(r'[A-Za-z]:[\\/]+Users[\\/]|/Users/[A-Za-z]|/home/[a-z]', re.I)),
    ('interpreter path', re.compile(r'anaconda3[\\/]envs|ProgramData[\\/]', re.I)),
    ('cloud path', re.compile(r'OneDrive', re.I)),
    ('e-mail', re.compile(r'[\w.+-]+@[\w-]+\.(?:com|org|net|edu|ac\.il|il)\b', re.I)),
    ('timestamp', re.compile(r'\b20\d{6}_\d{6}\b|\b20\d\d-\d\d-\d\d[ T]\d\d:\d\d|[+]0[23]00\b')),
]


def load_identifiers():
    """(identifiers, allowed substrings) from the two local files."""
    identifiers, allow = set(), []
    registry_path = os.path.join(CONFIGS, 'subjects.local.json')
    extra_path = os.path.join(CONFIGS, 'identifiers.local.json')
    if not os.path.exists(registry_path) and not os.path.exists(extra_path):
        sys.exit('No configs/subjects.local.json or configs/identifiers.local.json: '
                 'nothing to check against. The gate refuses to pass blind.')
    if os.path.exists(registry_path):
        with open(registry_path, encoding='utf-8') as handle:
            registry = json.load(handle)
        for key, entry in registry.items():
            if not key.startswith('_'):
                identifiers |= {str(entry[field]) for field in ('source_id', 'study_id')
                                if entry.get(field)}
    if os.path.exists(extra_path):
        with open(extra_path, encoding='utf-8') as handle:
            extra = json.load(handle)
        identifiers |= set(extra.get('identifiers', []))
        allow = list(extra.get('allow', []))
    return sorted(identifiers), allow


def identifier_patterns(identifiers):
    """One compiled pattern per identifier, by the rules in the module docstring."""
    patterns = []
    for ident in identifiers:
        quoted = re.escape(ident)
        if ident.isdigit():
            # A study number: whole, never as part of a longer number. A short one
            # (001) only quoted or as a file-name part, where it names someone.
            regex = (re.compile(r'(?<![0-9])%s(?![0-9])' % quoted) if len(ident) >= 4 else
                     re.compile(r'''(?<=['"_/\\])%s(?=['"_/\\.])''' % quoted))
        elif len(ident) >= 4:
            regex = re.compile(r'(?<![A-Za-z])%s(?![a-z])' % quoted, re.I)
        elif len(ident) == 1:
            # A one-letter code is every loop variable; only a recording name counts.
            regex = re.compile(r'(?<![A-Za-z0-9])%s(?=_(?:MI|mi)\d)' % quoted)
        else:
            # Quoted, or glued to an underscore on either side as in
            # group_AB_CD_..._LH_RH.json; an upper-case code also as a bare word.
            # A mixed-case code ('Ab') as a bare word is every sentence that
            # starts with that word.
            forms = [r'''(?<=['"])%s(?=['"])''', r'(?<=_)%s(?![A-Za-z0-9])',
                     r'(?<![A-Za-z0-9])%s(?=_)']
            if ident.isupper():
                forms.append(r'(?<![A-Za-z0-9])%s(?![A-Za-z0-9])')
            regex = re.compile('|'.join(form % quoted for form in forms))
        patterns.append(('identifier', regex))
    return patterns


def notebook_findings(text):
    """Stored outputs or execution counts in a notebook's JSON."""
    try:
        notebook = json.loads(text)
    except ValueError:
        return ['notebook: not valid JSON']
    problems = []
    for index, cell in enumerate(notebook.get('cells', [])):
        if cell.get('outputs'):
            problems.append('notebook: cell %d has stored outputs' % index)
        if cell.get('execution_count') is not None:
            problems.append('notebook: cell %d has an execution count' % index)
    return problems


def scan_text(label, text, patterns, allow):
    """Every hit in one file's text, as printable lines."""
    findings = []
    if label.endswith('.ipynb'):
        findings += ['%s: %s' % (label, problem) for problem in notebook_findings(text)]
    for number, line in enumerate(text.splitlines(), 1):
        cleaned = line
        for allowed in allow:
            cleaned = cleaned.replace(allowed, ' ' * len(allowed))
        for kind, regex in patterns:
            match = regex.search(cleaned)
            if match:
                findings.append('%s:%d: %s %r' % (label, number, kind, match.group(0)))
    return findings


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, check=True).stdout


def decode(blob):
    """Text of a blob, or None for a binary one."""
    if b'\0' in blob[:8192]:
        return None
    return blob.decode('utf-8', errors='replace')


def current_files():
    """(label, bytes) for every file that `git add -A` would commit."""
    names = git('ls-files', '--cached', '--others', '--exclude-standard', '-z').decode().split('\0')
    for name in filter(None, names):
        path = os.path.join(ROOT, name)
        if os.path.isfile(path):
            with open(path, 'rb') as handle:
                yield name, handle.read()


def history_files(rev):
    """(label, bytes) for every distinct blob in every commit reachable from rev,
    then every commit message."""
    seen = set()
    for commit in git('rev-list', rev).decode().split():
        listing = git('ls-tree', '-r', '-z', commit).decode().split('\0')
        for row in filter(None, listing):
            meta, name = row.split('\t', 1)
            sha = meta.split()[2]
            if meta.split()[1] != 'blob' or sha in seen:
                continue
            seen.add(sha)
            yield '%s:%s' % (commit[:7], name), git('cat-file', 'blob', sha)
        yield '%s:<message>' % commit[:7], git('log', '-1', '--format=%B', commit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--history', nargs='?', const='HEAD', metavar='REV',
                        help='scan every commit reachable from REV (default HEAD)')
    args = parser.parse_args(argv)

    identifiers, allow = load_identifiers()
    patterns = identifier_patterns(identifiers) + FIXED_PATTERNS
    source = history_files(args.history) if args.history else current_files()

    findings, binaries, scanned = [], 0, 0
    for label, blob in source:
        if label.endswith(SELF):
            continue
        text = decode(blob)
        if text is None:
            binaries += 1
            continue
        scanned += 1
        findings += scan_text(label, text, patterns, allow)

    for line in findings:
        print(line)
    print('%d text files scanned against %d identifiers, %d binary files skipped, %d findings.'
          % (scanned, len(identifiers), binaries, len(findings)))
    return 1 if findings else 0


if __name__ == '__main__':
    sys.exit(main())
