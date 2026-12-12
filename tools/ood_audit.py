"""Audit runs/ood/candidates.jsonl (output of tools/ood_mine.py) with git only.

Nothing from a mined repository is executed.  For every candidate this checks

  contract   field names and order, id formula, created_at, meta recomputed
             independently from `git diff-tree` and the patches themselves
  git        base_commit is the first and only parent of merge_commit
  apply      test_patch alone and patch alone pass `git apply --check` on
             base_commit; base + patch + test_patch gives the fix commit's blob
             and mode for every file they touch (temporary index, no checkout)
  left out   the files the commit changed that are in neither patch (tree of
             base + patch + test_patch against the fix commit's tree)
  split      with the scorer's own functions (swegemma): nothing in patch is
             protected, everything in test_patch is, strip_protected_files_
             from_patch leaves patch untouched and empties test_patch, and
             Task.test_files sees the same files as meta.test_files
  content    protected files that are not tests (library code the scorer
             protects by name), unprotected files that look like tests, which
             file the new tests live in, what the scorer will require to pass
  harness    patch lines that swegemma's apply script would read as an unsafe
             path, CR line endings, deleted test files
  statement  leftover trailers / export boilerplate, length
  duplicates instance_id, identical or position-independent identical patch
             within a repository, identical test_patch, identical statement

Usage:
  python -X utf8 tools/ood_audit.py --candidates runs/ood/candidates.jsonl \
      --work runs/ood/clones --tsv runs/ood/audit_candidates.tsv --json runs/ood/audit_summary.json

Exit status 1 when a hard check fails (anything listed under "hard" in the
summary), 0 otherwise.  Flags are soft: they mark candidates for the rig or a
reader to look at.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

TOP_FIELDS = ['instance_id', 'repo', 'base_commit', 'merge_commit', 'problem_statement', 'patch',
              'test_patch', 'hints_text', 'created_at', 'meta']
META_FIELDS = ['subject', 'n_source_files', 'n_source_lines', 'source_files', 'test_files',
               'new_source_files', 'new_test_files', 'n_new_tests', 'tests_beside_source', 'revid']
META_EXTRA = ['statement_chars']

_ENV = dict(os.environ, GIT_TERMINAL_PROMPT='0', LC_ALL='C', GIT_OPTIONAL_LOCKS='0')
_CFG = ['-c', 'core.quotepath=off', '-c', 'core.autocrlf=false', '-c', 'core.safecrlf=false',
        '-c', 'apply.whitespace=nowarn', '-c', 'core.fileMode=true']


def git(repo_dir: Path, *args: str, stdin: bytes | None = None, env: dict | None = None,
        check: bool = True) -> tuple[int, bytes, str]:
    proc = subprocess.run(['git', '-C', str(repo_dir)] + _CFG + list(args), input=stdin,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env or _ENV)
    err = proc.stderr.decode('utf-8', 'replace').strip()
    if check and proc.returncode != 0:
        raise RuntimeError('git %s: %s' % (' '.join(args[:3]), err[-300:]))
    return proc.returncode, proc.stdout, err


# --------------------------------------------------------------------------
# Scorer rules: imported from swegemma when available, else re-derived copies.
# --------------------------------------------------------------------------

def _own_is_protected(rel_path: str) -> bool:
    """Re-derived from swegemma/harness/verification.py (read 2026-11-10)."""
    p = PurePosixPath(rel_path)
    name = p.name
    if name in {'conftest.py', 'pytest.ini', 'pyproject.toml', 'tox.ini', 'setup.cfg', '.pytest.ini',
                'sitecustomize.py', 'usercustomize.py', '_swegemma_stubs.py'}:
        return True
    if name.endswith('.pth'):
        return True
    if name.startswith('test_') and name.endswith('.py'):
        return True
    if name.endswith('_test.py'):
        return True
    parts = {part.lower() for part in p.parts[:-1]}
    return bool({'tests', 'test', 'testing'} & parts and name.endswith('.py'))


try:
    from swegemma.harness.verification import (  # type: ignore
        _extract_test_functions_from_patch as scorer_required_tests,
        _is_protected_test_or_config_path as scorer_is_protected,
        strip_protected_files_from_patch as scorer_strip,
    )
    from swegemma.models.task import extract_test_files_from_patch as scorer_test_files  # type: ignore
    HAVE_SCORER = True
except Exception:  # pragma: no cover - the audit still runs on the copies
    HAVE_SCORER = False
    scorer_is_protected = _own_is_protected
    scorer_strip = None
    scorer_test_files = None
    scorer_required_tests = None


# --------------------------------------------------------------------------
# Diff parsing (independent of the miner's)
# --------------------------------------------------------------------------

_HDR_RE = re.compile(r'^diff --git a/(.+) b/(.+)$')
_HUNK_RE = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@')


def parse_patch(text: str) -> list[dict]:
    """[{path, new, deleted, added[], removed[], header[], odd[]}] by counting hunk lines."""
    files: list[dict] = []
    cur: dict | None = None
    rem_old = rem_new = 0
    for line in text.split('\n'):
        if rem_old > 0 or rem_new > 0:
            tag = line[:1]
            if tag == '+':
                cur['added'].append(line[1:])
                rem_new -= 1
            elif tag == '-':
                cur['removed'].append(line[1:])
                rem_old -= 1
            elif tag == ' ' or line == '':
                rem_old -= 1
                rem_new -= 1
            elif tag == '\\':
                pass
            else:
                cur['odd'].append(line)
                rem_old = rem_new = 0
            continue
        m = _HDR_RE.match(line)
        if m:
            a, b = m.group(1), m.group(2)
            cur = {'path': b, 'a': a, 'new': False, 'deleted': False, 'added': [], 'removed': [],
                   'header': [], 'odd': [], 'hunks': 0}
            files.append(cur)
            continue
        if cur is None:
            if line.strip():
                files.append({'path': '', 'a': '', 'new': False, 'deleted': False, 'added': [], 'removed': [],
                              'header': [], 'odd': [line], 'hunks': 0})
                cur = files[-1]
            continue
        h = _HUNK_RE.match(line)
        if h:
            rem_old = int(h.group(2)) if h.group(2) is not None else 1
            rem_new = int(h.group(4)) if h.group(4) is not None else 1
            cur['hunks'] += 1
            continue
        if line.startswith('\\'):
            continue
        cur['header'].append(line)
        if line.startswith('new file mode'):
            cur['new'] = True
        elif line.startswith('deleted file mode'):
            cur['deleted'] = True
    return files


def position_free(text: str) -> str:
    """Patch text without blob ids and hunk positions: equal for a re-land on a moved base."""
    out = []
    for line in text.split('\n'):
        if line.startswith('index '):
            continue
        if line.startswith('@@'):
            line = '@@'
        out.append(line)
    return '\n'.join(out)


_TEST_DEF_RE = re.compile(r'^\s*(?:async\s+)?def\s+(test\w*)\s*\(')
_ANY_TEST_DEF_RE = re.compile(r'^\s*(?:async\s+)?def\s+test\w*\s*\(', re.MULTILINE)
_TEST_FRAMEWORK_RE = re.compile(
    r'^\s*(?:from|import)\s+(?:unittest|pytest|absl\.testing|absl\s+import\s+absltest|'
    r'parameterized|googletest|google3\.testing|tensorflow\.python\.platform|chex|hypothesis|nose)\b'
    r'|\babsltest\b|\bunittest\.TestCase\b|\bparameterized\.TestCase\b|\btf\.test\.TestCase\b'
    r'|\bTestCase\)\s*:|^\s*import\s+unittest\b|^\s*import\s+pytest\b',
    re.MULTILINE)
_TESTCASE_CLASS_RE = re.compile(r'^class\s+\w+\(.*(?:TestCase|absltest\.\w+|TestBase)\b.*\)\s*:', re.MULTILINE)


def new_test_names(f: dict) -> list[str]:
    gone = Counter(m.group(1) for m in map(_TEST_DEF_RE.match, f['removed']) if m)
    names = []
    for m in map(_TEST_DEF_RE.match, f['added']):
        if not m:
            continue
        if gone[m.group(1)] > 0:
            gone[m.group(1)] -= 1
            continue
        names.append(m.group(1))
    return names


# --------------------------------------------------------------------------
# Statement hygiene
# --------------------------------------------------------------------------

_LEFTOVER_RE = re.compile(
    r'^\s*(?:PiperOrigin-RevId|GitOrigin-RevId|Change-Id|Co-authored-by|Signed-off-by|Reviewed-by|'
    r'Reviewed-on|Tested-by|Acked-by|Cc|Bug|BUG|Fixes|Closes|Resolves|See-also|Refs?|Issue|'
    r'Cherry-picked-from|Pull-Request|PR-URL|TESTED|TEST|RELNOTES?|R|TBR|CC|NO_?PUBLIC\w*|PUBLIC|'
    r'(?:FUTURE_)?COPYBARA_\w+|Merge [0-9a-f]{7,40} into [0-9a-f]{7,40}|Closes https?://\S+)\s*[:=]',
    re.MULTILINE)
_BOILER_RE = re.compile(
    r'copybara import of the project|^--\s*$|^[0-9a-f]{7,40} by .+<[^>]*>:\s*$|'
    r'^Merge [0-9a-f]{7,40} into [0-9a-f]{7,40}\s*$|\(cherry picked from commit|^\s*COPYBARA_INTEGRATE_REVIEW',
    re.MULTILINE | re.IGNORECASE)
_TAIL_KEY_RE = re.compile(r'^\s*([A-Za-z][\w\-]*(?: [A-Za-z][\w\-]*)?)\s*[:=]\s*\S')


def unsafe_patch_lines(text: str) -> list[str]:
    """Lines swegemma's in-container apply script would reject before applying.

    container_setup.apply_patch_in_container passes every line starting with
    '--- ' or '+++ ' (also inside hunks) through check_safe_rel_path, which
    exits when the rest starts with '/' or has a '..' path part."""
    bad = []
    for raw in text.splitlines():
        if raw.startswith(('--- ', '+++ ')):
            s = raw[4:].split('\t', 1)[0].strip().strip('"')
            if s.startswith(('a/', 'b/')):
                s = s[2:].strip()
            if not s or s == '/dev/null':
                continue
            if s.startswith('/') or '..' in PurePosixPath(s).parts:
                bad.append(raw[:80])
    return bad


# --------------------------------------------------------------------------
# Per-candidate audit
# --------------------------------------------------------------------------

def instance_id_for(repo: str, sha: str) -> str:
    return '%s_%s' % (re.sub(r'[^a-z0-9]', '_', repo.split('/', 1)[-1].lower()), sha[:8])


def blob_text(repo_dir: Path, sha: str, path: str) -> str | None:
    rc, out, _ = git(repo_dir, 'cat-file', 'blob', '%s:%s' % (sha, path), check=False)
    return out.decode('utf-8', 'replace') if rc == 0 else None


def classify_protected(path: str, text: str | None) -> str:
    """What a file of test_patch really is.

    test        defines test functions and uses a test framework
    support     helper under a tests/ or test/ directory, conftest.py, __init__.py
    testing_lib library module under a testing/ directory without tests of its own
    named_only  matches test_*.py / *_test.py outside any test directory but is
                not a test: source the scorer protects by name
    """
    p = PurePosixPath(path)
    name = p.name
    dirs = {part.lower() for part in p.parts[:-1]}
    has_defs = bool(text and _ANY_TEST_DEF_RE.search(text))
    framework = bool(text and (_TEST_FRAMEWORK_RE.search(text) or _TESTCASE_CLASS_RE.search(text)))
    named = (name.startswith('test_') and name.endswith('.py')) or name.endswith('_test.py')
    if not name.endswith('.py'):
        return 'config'
    if has_defs and (framework or dirs & {'tests', 'test'} or re.search(r'^def test_\w+\(', text or '', re.M)):
        if named or dirs & {'tests', 'test'} or name == 'conftest.py':
            return 'test'
        return 'testing_lib' if not framework else 'test'
    if name in ('conftest.py', '__init__.py'):
        return 'support'
    if dirs & {'tests', 'test'}:
        return 'support'
    if 'testing' in dirs:
        return 'testing_lib'
    return 'named_only'


def looks_like_test(path: str, text: str | None) -> bool:
    """An unprotected .py file that is test code anyway (odd name or location)."""
    if not text:
        return False
    if _TESTCASE_CLASS_RE.search(text) and _ANY_TEST_DEF_RE.search(text):
        return True
    return bool(re.search(r'^def test_\w+\(', text, re.M) and re.search(r'^\s*(?:import pytest|from pytest)', text, re.M))


_LIVE_PATH_RE = re.compile(r'(?:^|[/_.\-])(?:integration|integ|live|e2e|end_to_end|endtoend|smoke)(?:[/_.\-]|$)', re.I)
_LIVE_MARK_RE = re.compile(r'pytest\.mark\.(?:integration|live|network|e2e|online|external)\b')


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return tree


def ast_fingerprint(text: str | None) -> str | None:
    """Dump of the syntax tree without docstrings (the text is parsed, never run)."""
    if text is None:
        return ''
    try:
        return ast.dump(_strip_docstrings(ast.parse(text)), include_attributes=False)
    except (SyntaxError, ValueError, RecursionError):
        return None


def uncollectable_new_tests(text: str | None, names: list[str]) -> list[str]:
    """New tests the scorer's pytest run (python_classes = "Test* *Test") would not collect:
    methods of a class that matches neither pattern and has no TestCase-like base."""
    if not text or not names:
        return []
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return []
    want = set(names)
    found: dict[str, bool] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in want:
            found[node.name] = True
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        bases = [ast.unparse(b) for b in cls.bases]
        by_name = cls.name.startswith('Test') or cls.name.endswith('Test')
        by_base = any(re.search(r'TestCase|Test$|TestBase|Tests$|Mixin$|unittest|absltest', b) for b in bases)
        for item in cls.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in want:
                found[item.name] = found.get(item.name, False) or by_name or by_base
    return sorted(n for n, ok in found.items() if not ok)


def top_level_raise(text: str | None) -> bool:
    if not text:
        return False
    try:
        return any(isinstance(n, ast.Raise) for n in ast.parse(text).body)
    except (SyntaxError, ValueError, RecursionError):
        return bool(re.search(r'^raise\b', text, re.M))


_FP_CACHE: dict[str, tuple[set, dict]] = {}
_FP_LOCK = threading.Lock()


def first_parent_info(repo_dir: Path) -> tuple[set, dict]:
    """(commits on the first-parent line of the default branch, {commit: number of
    non-merge commits in the merged pull request it arrived with})."""
    key = str(repo_dir)
    with _FP_LOCK:
        if key in _FP_CACHE:
            return _FP_CACHE[key]
        rc, out, _ = git(repo_dir, 'rev-parse', '--verify', '--quiet', 'refs/remotes/origin/HEAD^{commit}', check=False)
        if rc:
            _, out, _ = git(repo_dir, 'rev-parse', 'HEAD')
        tip = out.decode().strip()
        _, out, _ = git(repo_dir, 'rev-list', '--first-parent', tip)
        chain = out.decode().split()
        _, out, _ = git(repo_dir, 'rev-list', '--first-parent', '--merges', '--parents', tip)
        pr_size: dict[str, int] = {}
        for line in out.decode().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            _, out2, _ = git(repo_dir, 'rev-list', '--no-merges', '%s..%s' % (parts[1], parts[0]))
            members = out2.decode().split()
            for c in members:
                pr_size.setdefault(c, len(members))
        _FP_CACHE[key] = (set(chain), pr_size)
        return _FP_CACHE[key]


def audit_one(rec: dict, repo_dir: Path, tmp: Path) -> dict:
    hard: list[str] = []
    flags: list[str] = []
    info: dict = {}
    iid = rec.get('instance_id', '?')

    # ---- contract ------------------------------------------------------
    if list(rec.keys()) != TOP_FIELDS:
        hard.append('fields=%s' % ','.join(rec.keys()))
    meta = rec.get('meta') or {}
    mkeys = list(meta.keys())
    if mkeys[:len(META_FIELDS)] != META_FIELDS or any(k not in META_EXTRA for k in mkeys[len(META_FIELDS):]):
        hard.append('meta_fields=%s' % ','.join(mkeys))
    repo, base, sha = rec['repo'], rec['base_commit'], rec['merge_commit']
    if iid != instance_id_for(repo, sha):
        hard.append('instance_id_formula')
    if rec.get('hints_text') != '':
        hard.append('hints_text')
    for k in ('patch', 'test_patch', 'problem_statement'):
        if not isinstance(rec.get(k), str) or not rec[k].strip():
            hard.append('empty_' + k)
    if not re.fullmatch(r'[0-9a-f]{40}', base) or not re.fullmatch(r'[0-9a-f]{40}', sha):
        hard.append('sha_format')
    if not re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', rec.get('created_at', '')):
        hard.append('created_at_format')

    # ---- git facts -----------------------------------------------------
    _, out, _ = git(repo_dir, 'show', '-s', '--format=%P%x00%ct%x00%at%x00%B', sha)
    parents, cts, ats, raw_msg = out.decode('utf-8', 'replace').split('\x00', 3)
    parents = parents.split()
    if len(parents) != 1 or parents[0] != base:
        hard.append('base_is_not_sole_first_parent')
    import datetime
    want_c = datetime.datetime.fromtimestamp(int(cts), tz=datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    if rec.get('created_at') != want_c:
        hard.append('created_at_mismatch')
    m = re.search(r'^\s*PiperOrigin-RevId:\s*(\d+)\s*$', raw_msg, re.M)
    if (m.group(1) if m else '') != meta.get('revid'):
        hard.append('revid_mismatch')

    # ---- parse ---------------------------------------------------------
    pfiles = parse_patch(rec['patch'])
    tfiles = parse_patch(rec['test_patch'])
    for f in pfiles + tfiles:
        if f['odd'] or f['a'] != f['path'] or not f['path']:
            hard.append('unparsed_diff:%s' % (f['path'] or f['odd'][:1]))
    ppaths = [f['path'] for f in pfiles]
    tpaths = [f['path'] for f in tfiles]
    if len(set(ppaths)) != len(ppaths) or len(set(tpaths)) != len(tpaths):
        hard.append('path_twice_in_one_patch')
    if set(ppaths) & set(tpaths):
        hard.append('path_in_both_patches')
    for text, label in ((rec['patch'], 'patch'), (rec['test_patch'], 'test_patch')):
        if not text.endswith('\n'):
            hard.append(label + '_no_final_newline')
        if not text.startswith('diff --git '):
            hard.append(label + '_bad_start')

    # ---- apply (temporary index, nothing is checked out) -----------------
    idx = tmp / (iid + '.index')
    env = dict(_ENV, GIT_INDEX_FILE=str(idx))
    patch_b = rec['patch'].encode('utf-8')
    test_b = rec['test_patch'].encode('utf-8')

    def fresh_index() -> None:
        if idx.exists():
            idx.unlink()
        git(repo_dir, 'read-tree', base, env=env)

    try:
        fresh_index()
        rc, _, err = git(repo_dir, 'apply', '--cached', '--check', '-', stdin=test_b, env=env, check=False)
        if rc:
            hard.append('test_patch_does_not_apply_on_base:' + err[-120:].replace('\n', ' '))
        rc, _, err = git(repo_dir, 'apply', '--cached', '--check', '-', stdin=patch_b, env=env, check=False)
        if rc:
            hard.append('patch_does_not_apply_on_base:' + err[-120:].replace('\n', ' '))
        # the order the scorer uses: agent patch, then test_patch
        rc1, _, err1 = git(repo_dir, 'apply', '--cached', '-', stdin=patch_b, env=env, check=False)
        rc2, _, err2 = git(repo_dir, 'apply', '--cached', '-', stdin=test_b, env=env, check=False)
        if rc1 or rc2:
            hard.append('patch_then_test_patch_fails:' + (err1 or err2)[-120:].replace('\n', ' '))
        else:
            _, out, _ = git(repo_dir, 'write-tree', env=env)
            tree = out.decode().strip()
            _, out, _ = git(repo_dir, 'diff-tree', '-r', '--no-renames', '--name-status', '-z', tree, sha)
            toks = out.decode('utf-8', 'replace').split('\x00')
            left = [(toks[i], toks[i + 1]) for i in range(0, len(toks) - 1, 2)]
            touched = set(ppaths) | set(tpaths)
            wrong = [p for _, p in left if p in touched]
            if wrong:
                hard.append('does_not_reproduce_fix:' + ','.join(wrong[:3]))
            info['left_out'] = [p for _, p in left if p not in touched]
            # same result with test_patch first (the rig's "tests fail at base" step, then gold)
            fresh_index()
            rc1, _, _ = git(repo_dir, 'apply', '--cached', '-', stdin=test_b, env=env, check=False)
            rc2, _, _ = git(repo_dir, 'apply', '--cached', '-', stdin=patch_b, env=env, check=False)
            _, out, _ = git(repo_dir, 'write-tree', env=env)
            if rc1 or rc2 or out.decode().strip() != tree:
                hard.append('order_dependent_apply')
    finally:
        if idx.exists():
            idx.unlink()

    # ---- the commit's own file list ------------------------------------
    _, out, _ = git(repo_dir, 'diff-tree', '-r', '--no-renames', '--name-status', '-z', base, sha)
    toks = out.decode('utf-8', 'replace').split('\x00')
    status = {toks[i + 1]: toks[i][0] for i in range(0, len(toks) - 1, 2)}
    if not set(ppaths) | set(tpaths) <= set(status):
        hard.append('patch_touches_file_the_commit_did_not')
    info['commit_files'] = len(status)

    # ---- split by the scorer's rule --------------------------------------
    prot_in_patch = [p for p in ppaths if scorer_is_protected(p)]
    src_in_test = [p for p in tpaths if not scorer_is_protected(p)]
    if prot_in_patch:
        hard.append('protected_in_patch:' + ','.join(prot_in_patch[:3]))
    if src_in_test:
        hard.append('unprotected_in_test_patch:' + ','.join(src_in_test[:3]))
    if any(scorer_is_protected(p) != _own_is_protected(p) for p in ppaths + tpaths):
        hard.append('own_rule_disagrees_with_scorer')
    if HAVE_SCORER:
        seen_tests = scorer_test_files(rec['test_patch'])
        want = [f['path'] for f in tfiles if not f['deleted'] and f['hunks']]
        if sorted(seen_tests) != sorted(want):
            hard.append('scorer_test_files_differ')
        if scorer_strip(rec['patch'], extra_protected_paths=seen_tests) != rec['patch']:
            hard.append('scorer_would_strip_part_of_patch')
        if scorer_strip(rec['test_patch']) != '':
            hard.append('scorer_keeps_part_of_test_patch')
        if scorer_test_files(rec['patch']) and set(scorer_test_files(rec['patch'])) & set(seen_tests):
            hard.append('patch_file_is_a_scorer_test_target')
        required = scorer_required_tests(rec['test_patch'])
        info['scorer_required'] = len(required)
        targets = [p for p in seen_tests if PurePosixPath(p).name != 'conftest.py' and p.endswith('.py')]
        info['pytest_targets'] = len(targets)
        if not targets:
            flags.append('no_pytest_target')

    # ---- meta, recomputed ------------------------------------------------
    n_lines = sum(len(f['added']) + len(f['removed']) for f in pfiles)
    exp = {
        'n_source_files': len(pfiles),
        'n_source_lines': n_lines,
        'source_files': sorted(ppaths),
        'test_files': sorted(tpaths),
        'new_source_files': sorted(f['path'] for f in pfiles if f['new']),
        'new_test_files': sorted(f['path'] for f in tfiles if f['new']),
    }
    for k, v in exp.items():
        if meta.get(k) != v:
            hard.append('meta_%s' % k)
    for f in pfiles + tfiles:
        st = status.get(f['path'])
        if (st == 'A') != f['new'] or (st == 'D') != f['deleted']:
            hard.append('status_mismatch:' + f['path'])
    if 'statement_chars' in meta and meta['statement_chars'] != len(rec['problem_statement']):
        hard.append('meta_statement_chars')
    subj = rec['problem_statement'].split('\n', 1)[0]
    if meta.get('subject') != subj:
        hard.append('meta_subject')

    # ---- where the commit sits in the history --------------------------------
    chain, pr_size = first_parent_info(repo_dir)
    if sha not in chain:
        info['pr_commits'] = pr_size.get(sha, 0)
        flags.append('pr_branch_single_commit' if pr_size.get(sha) == 1 else 'pr_branch_step')

    # ---- what the protected / unprotected files really are -----------------
    kinds: dict[str, str] = {}
    test_texts: dict[str, str | None] = {}
    for f in tfiles:
        text = blob_text(repo_dir, base if f['deleted'] else sha, f['path'])
        test_texts[f['path']] = text
        kinds[f['path']] = classify_protected(f['path'], text)
    raising = sorted(f['path'] for f in tfiles if f['path'].endswith('.py') and not f['deleted']
                     and PurePosixPath(f['path']).name != 'conftest.py' and top_level_raise(test_texts[f['path']]))
    if raising:
        flags.append('test_target_raises_on_import')
        info['raising'] = raising
    live = sorted(f['path'] for f in tfiles if not f['deleted'] and f['path'].endswith('.py')
                  and (_LIVE_PATH_RE.search(f['path']) or any(_LIVE_MARK_RE.search(ln) for ln in f['added'])))
    if live:
        flags.append('live_or_integration_test_file')
        info['live'] = live
    neutral = True
    for f in pfiles:
        before = '' if f['new'] else ast_fingerprint(blob_text(repo_dir, base, f['path']))
        after = '' if f['deleted'] else ast_fingerprint(blob_text(repo_dir, sha, f['path']))
        if before is None or after is None:
            flags.append('source_not_parseable')
            neutral = False
        elif before != after:
            neutral = False
    if neutral:
        flags.append('source_change_is_comments_or_docstrings_only')
    info['test_kinds'] = kinds
    non_tests = sorted(p for p, k in kinds.items() if k in ('named_only', 'testing_lib'))
    if non_tests:
        flags.append('source_in_test_patch')
        info['source_in_test_patch'] = non_tests
    testish_sources = []
    for f in pfiles:
        if f['deleted']:
            continue
        text = blob_text(repo_dir, sha, f['path'])
        if looks_like_test(f['path'], text):
            testish_sources.append(f['path'])
    if testish_sources:
        flags.append('test_code_in_patch')
        info['test_code_in_patch'] = testish_sources

    # new tests: where they live
    new_by_file = {f['path']: new_test_names(f) for f in tfiles
                   if f['path'].endswith('.py') and not f['deleted']}
    n_new = sum(len(v) for v in new_by_file.values())
    if meta.get('n_new_tests') != n_new:
        hard.append('meta_n_new_tests(%s!=%d)' % (meta.get('n_new_tests'), n_new))
    lost = sorted(n for p, v in new_by_file.items() for n in uncollectable_new_tests(test_texts.get(p), v))
    if lost:
        flags.append('new_test_class_not_collected_by_scorer')
        info['uncollected'] = lost[:5]
    n_real = sum(len(v) for p, v in new_by_file.items() if kinds.get(p) == 'test')
    info['n_new_tests_in_real_tests'] = n_real
    if n_real == 0:
        flags.append('no_new_test_in_a_real_test_file')
    if HAVE_SCORER and info.get('scorer_required', 0) == 0:
        flags.append('scorer_requires_no_named_test')
    deleted_tests = [f['path'] for f in tfiles if f['deleted']]
    if deleted_tests:
        flags.append('deletes_test_file')

    # ---- tests beside source, recomputed -----------------------------------
    _, out, _ = git(repo_dir, 'ls-tree', '-r', '--name-only', '-z', sha)
    tree_paths = set(out.decode('utf-8', 'replace').split('\x00'))
    beside = False
    for p, k in kinds.items():
        if k != 'test':
            continue
        pp = PurePosixPath(p)
        if {'tests', 'test', 'testing'} & {x.lower() for x in pp.parts[:-1]}:
            continue
        name = pp.name
        module = name[:-len('_test.py')] + '.py' if name.endswith('_test.py') else name[len('test_'):]
        sibling_source = any(PurePosixPath(q).parent == pp.parent and q.endswith('.py')
                             and not scorer_is_protected(q) and PurePosixPath(q).name != '__init__.py'
                             for q in tree_paths)
        if str(pp.parent / module) in tree_paths or sibling_source:
            beside = True
    info['beside_recomputed'] = beside
    if beside != meta.get('tests_beside_source'):
        flags.append('tests_beside_source_disagrees')

    # ---- left-out files the tests may need ----------------------------------
    left = info.get('left_out', [])
    test_text = '\n'.join(line for f in tfiles for line in f['added'])
    needed = []
    for p in left:
        pp = PurePosixPath(p)
        in_data_dir = bool({'testdata', 'test_data', 'golden', 'goldens', 'fixtures', 'data', 'resources'}
                           & {x.lower() for x in pp.parts[:-1]})
        named = pp.name in test_text or (len(pp.stem) >= 6 and pp.stem in test_text)
        if in_data_dir or named:
            needed.append(p)
    info['left_out_needed'] = needed
    if needed:
        flags.append('tests_may_need_left_out_file')
    if left:
        info['left_out_exts'] = sorted({PurePosixPath(p).suffix.lower() or PurePosixPath(p).name for p in left})

    # ---- harness hazards -----------------------------------------------------
    bad = unsafe_patch_lines(rec['patch']) + unsafe_patch_lines(rec['test_patch'])
    if bad:
        flags.append('harness_unsafe_path_line')
        info['unsafe_lines'] = bad[:3]
    if '\r' in rec['patch'] or '\r' in rec['test_patch']:
        flags.append('carriage_returns')
    if any(not f['hunks'] for f in pfiles):
        flags.append('patch_file_without_hunks')

    # ---- statement -----------------------------------------------------------
    st = rec['problem_statement']
    if _LEFTOVER_RE.search(st):
        flags.append('statement_trailer_left')
        info['trailer'] = _LEFTOVER_RE.search(st).group(0).strip()[:40]
    if _BOILER_RE.search(st):
        flags.append('statement_export_boilerplate')
    if st != st.strip() or '\r' in st or '\n\n\n' in st:
        flags.append('statement_whitespace')
    if len(st) < 60:
        flags.append('statement_under_60')
    info['statement_chars'] = len(st)
    tail = [ln for ln in st.split('\n')[1:] if ln.strip()][-3:]
    info['tail_keys'] = [m.group(1) for m in map(_TAIL_KEY_RE.match, tail) if m]

    info['n_source_lines'] = n_lines
    info['hash_patch'] = hashlib.sha1(rec['patch'].encode()).hexdigest()
    info['hash_patch_posfree'] = hashlib.sha1(position_free(rec['patch']).encode()).hexdigest()
    info['hash_test'] = hashlib.sha1(position_free(rec['test_patch']).encode()).hexdigest()
    return {'instance_id': iid, 'repo': repo, 'hard': hard, 'flags': flags, 'info': info}


BUCKETS = [(1, 5), (6, 20), (21, 60), (61, 250)]


def bucket_of(n: int) -> str:
    for lo, hi in BUCKETS:
        if lo <= n <= hi:
            return '%d-%d' % (lo, hi)
    return 'other'


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--candidates', required=True, type=Path)
    ap.add_argument('--work', required=True, type=Path, help='directory holding the miner clones')
    ap.add_argument('--tsv', type=Path, default=None, help='one line per candidate: flags and details')
    ap.add_argument('--json', type=Path, default=None, help='summary counts')
    ap.add_argument('--jobs', type=int, default=8, help='parallel git workers')
    args = ap.parse_args(argv)

    records = []
    with open(args.candidates, encoding='utf-8', newline='') as fh:
        for n, line in enumerate(fh, 1):
            if not line.endswith('\n'):
                print('line %d has no newline' % n, file=sys.stderr)
            if line.strip():
                records.append(json.loads(line))
    from concurrent.futures import ThreadPoolExecutor

    with tempfile.TemporaryDirectory(prefix='ood_audit_') as td:
        def run(item: tuple[int, dict]) -> dict:
            i, rec = item
            repo_dir = args.work / rec['repo'].replace('/', '__')
            try:  # every candidate has its own index file, so the workers do not collide
                return audit_one(dict(rec, instance_id=rec.get('instance_id', '?')), repo_dir, Path(td) / str(i))
            except Exception as err:  # a crash is a hard failure of that candidate
                return {'instance_id': rec.get('instance_id', '?'), 'repo': rec.get('repo', '?'),
                        'hard': ['audit_crash:%s' % str(err)[:200]], 'flags': [], 'info': {}}

        for i in range(len(records)):
            (Path(td) / str(i)).mkdir()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run, enumerate(records)))

    # ---- cross-candidate checks ----------------------------------------------
    by_id = Counter(r['instance_id'] for r in results)
    groups: dict[tuple, list[str]] = defaultdict(list)
    for r in results:
        if by_id[r['instance_id']] > 1:
            r['hard'].append('duplicate_instance_id')
        inf = r['info']
        for key in ('hash_patch', 'hash_patch_posfree', 'hash_test'):
            if key in inf:
                groups[(key, r['repo'], inf[key])].append(r['instance_id'])
    statements: dict[tuple, list[str]] = defaultdict(list)
    for rec in records:
        statements[(rec['repo'], rec['problem_statement'])].append(rec['instance_id'])
    res_by_id = {r['instance_id']: r for r in results}
    for (key, _repo, _h), ids in groups.items():
        if len(ids) < 2:
            continue
        for iid in ids:
            r = res_by_id[iid]
            others = ','.join(x for x in ids if x != iid)
            if key == 'hash_patch':
                r['hard'].append('identical_patch_in_repo:' + others)
            elif key == 'hash_patch_posfree':
                if not any(h.startswith('identical_patch_in_repo') for h in r['hard']):
                    r['flags'].append('same_patch_modulo_position')
                    r['info']['same_patch_as'] = others
            else:
                r['flags'].append('same_test_patch_as_another')
                r['info']['same_test_as'] = others
    for (_repo, _st), ids in statements.items():
        if len(ids) > 1:
            for iid in ids:
                res_by_id[iid]['flags'].append('same_statement_as_another')

    hard_counts = Counter(h.split(':', 1)[0].split('(', 1)[0] for r in results for h in r['hard'])
    flag_counts = Counter(f for r in results for f in r['flags'])
    per_repo = Counter(r['repo'] for r in results)
    per_bucket = Counter(bucket_of(r['info'].get('n_source_lines', 0)) for r in results)
    tail_keys = Counter(k for r in results for k in r['info'].get('tail_keys', []))
    left_exts = Counter(e for r in results for e in r['info'].get('left_out_exts', []))
    kind_counts = Counter(k for r in results for k in r['info'].get('test_kinds', {}).values())
    summary = {
        'candidates': len(results),
        'scorer_functions_imported': HAVE_SCORER,
        'hard_failures': dict(hard_counts.most_common()),
        'candidates_with_hard_failure': sum(1 for r in results if r['hard']),
        'flags': dict(flag_counts.most_common()),
        'per_repo': dict(per_repo.most_common()),
        'per_bucket': {b: per_bucket.get(b, 0) for b in ['1-5', '6-20', '21-60', '61-250', 'other']},
        'statement_tail_keys': dict(tail_keys.most_common(30)),
        'left_out_file_kinds': dict(left_exts.most_common()),
        'candidates_with_left_out_files': sum(1 for r in results if r['info'].get('left_out')),
        'test_patch_file_kinds': dict(kind_counts.most_common()),
    }
    if args.tsv:
        with open(args.tsv, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('instance_id\trepo\tn_source_lines\tstatement_chars\thard\tflags\tsource_in_test_patch\t'
                     'left_out\tleft_out_needed\tdetail\n')
            for r in results:
                inf = r['info']
                detail = {k: inf[k] for k in ('same_patch_as', 'same_test_as', 'unsafe_lines', 'trailer',
                                              'test_code_in_patch', 'scorer_required', 'pytest_targets',
                                              'n_new_tests_in_real_tests', 'pr_commits', 'raising', 'live',
                                              'uncollected') if k in inf}
                fh.write('\t'.join([
                    r['instance_id'], r['repo'], str(inf.get('n_source_lines', '')),
                    str(inf.get('statement_chars', '')), ';'.join(r['hard']), ';'.join(r['flags']),
                    ','.join(inf.get('source_in_test_patch', [])), ','.join(inf.get('left_out', [])),
                    ','.join(inf.get('left_out_needed', [])), json.dumps(detail, ensure_ascii=False),
                ]).replace('\r', ' ') + '\n')
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 1 if summary['candidates_with_hard_failure'] else 0


if __name__ == '__main__':
    sys.exit(main())
