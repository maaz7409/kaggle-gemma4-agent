"""Mine out-of-distribution proxy tasks from Google-exported public repositories.

The leaderboard's hidden tasks come from private repositories that look
Google-internal (tests beside the module as <name>_test.py, changelist
descriptions as task statements).  This miner walks public repositories whose
commits are Copybara exports and keeps the commits that look like such a task:
a small source change that ships together with at least one new test.

For every repository it
  1. makes (or reuses) a blob-less partial clone under --work,
  2. walks the non-merge commits of the default branch since --since,
  3. classifies each changed path as TEST, SOURCE or OTHER (TEST is the
     scorer's own "protected path" rule, copied from
     swegemma/harness/verification.py::_is_protected_test_or_config_path),
  4. applies the filters listed in FUNNEL_STAGES below,
  5. writes one JSON object per kept commit (the shared candidate contract):
     instance_id, repo, base_commit, merge_commit, problem_statement, patch,
     test_patch, hints_text, created_at, meta.

A commit is kept only if all of this holds: it is a commit the default branch
received as one change (on its first-parent line, or the only commit of a
merged pull request - not one step of a multi-commit pull request branch); a
SOURCE file changed; a TEST .py file was added or modified and its diff adds a
"def test..." that it does not also remove; no build / packaging / dependency /
runner-config file changed; no other non-Python file changed, except
documentation, .pyi stubs and developer-tool configuration (.gitignore,
.pylintrc ...), which are left out of both patches; at most 8 SOURCE files and
250 changed SOURCE lines; the cleaned message has at least 60 characters; the
subject is not a bulk or automated change, a version or dependency bump, a
lint / typing / formatting / rename sweep, a revert, or an "add tests /
coverage" commit; no changed scorer-protected file is really library source
(mobly/base_test.py, openhtf/core/test_state.py ...: the scorer would strip it
from a submission, so it can sit in neither patch); no changed test file is a
live / integration test or raises when imported (the scorer runs every .py
file of test_patch as a pytest target and fails the task on any error or on a
skipped new test); and no newer kept commit of the same repository carries the
same message.

Message cleaning drops trailer lines (PiperOrigin-RevId, Change-Id,
Co-authored-by, Signed-off-by, Reviewed-by, COPYBARA_*, FUTURE_COPYBARA_* ...)
and the dashed rule GitHub puts in front of them, unwraps "Copybara import of
the project:" to the imported commit message and strips a trailing "(#123)"
from the subject.  Diffs are taken without rename detection, so a moved file is
a deletion plus an addition.

Deterministic for a given clone state: no network access is needed once the
clones and the blobs of the surviving commits are local, output order is the
repository order of --repos-file then `git log` order, and the report's random
examples use --seed.  Existing clones are reused as they are; pass --fetch to
move them to the remote's current tip first.  Standard library only; git runs
through subprocess.  Nothing from a mined repository is ever executed (the
changed test files of a surviving commit are parsed with `ast`, never run).

Usage:
  .venv/Scripts/python -X utf8 tools/ood_mine.py --repos-file evals/ood-repos.txt --since 2025-02-01 --work runs/ood/clones --out runs/ood/candidates.jsonl

Optional: --report runs/ood/mine_report.md  (funnel, size buckets, examples)
          --audit  runs/ood/mine_audit.tsv  (one line per commit seen: verdict and
                   why; for kept commits, "unnamed=" lists names the tests need
                   that the statement never mentions)
          --until YYYY-MM-DD, --only owner/name (repeatable), --fetch, --seed N
"""

from __future__ import annotations

import argparse
import ast
import datetime
import json
import os
import random
import re
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path, PurePosixPath

# --------------------------------------------------------------------------
# Path classification
# --------------------------------------------------------------------------

# Verbatim copy of the name set in
# swegemma/harness/verification.py::_is_protected_test_or_config_path.
PROTECTED_NAMES = frozenset({
    'conftest.py',
    'pytest.ini',
    'pyproject.toml',
    'tox.ini',
    'setup.cfg',
    '.pytest.ini',
    'sitecustomize.py',
    'usercustomize.py',
    '_swegemma_stubs.py',
})
PROTECTED_DIR_PARTS = frozenset({'tests', 'test', 'testing'})


def is_protected_test_or_config_path(rel_path: str) -> bool:
    """The scorer's rule for paths an agent patch may not touch (exact port).

    submit_patch (swegemma/tools/execution.py) strips every diff section whose
    path satisfies this rule, or is a file of the task's test_patch, from the
    agent's submission, so a change to such a file can never be part of the
    solution: it has to live in test_patch.
    """
    p = PurePosixPath(rel_path)
    name = p.name
    if name in PROTECTED_NAMES:
        return True
    if name.endswith('.pth'):
        return True
    if name.startswith('test_') and name.endswith('.py'):
        return True
    if name.endswith('_test.py'):
        return True
    parts = {part.lower() for part in p.parts[:-1]}
    return bool(PROTECTED_DIR_PARTS & parts and name.endswith('.py'))


def classify(path: str) -> str:
    """TEST (scorer-protected, includes test_*.py / *_test.py / conftest.py),
    SOURCE (any other .py) or OTHER (everything else)."""
    if is_protected_test_or_config_path(path):
        return 'TEST'
    if path.endswith('.py'):
        return 'SOURCE'
    return 'OTHER'


# --------------------------------------------------------------------------
# What a scorer-protected .py file really is
# --------------------------------------------------------------------------
#
# The scorer protects by name, so three different things end up protected:
#   test     a module of tests
#   support  test helpers: conftest.py, fixtures, fakes, test_utils.py ...
#   source   library code that happens to be called test_*.py / *_test.py
#            (mobly/base_test.py, openhtf/core/test_state.py,
#            weatherbenchX/statistical_inference/t_test.py)
# A commit that changes a "source" one cannot be a task: the scorer strips the
# file from any submission, so the change cannot be in `patch`, and it is not
# test code, so it does not belong in `test_patch`; worse, the scorer hands
# every .py file of test_patch to pytest, which then collects the module's
# test_* functions as tests.

_TEST_BASE_RE = re.compile(r'TestCase|absltest|unittest|googletest|parameterized|TestBase|Tests?$')
_SUPPORT_WORDS = frozenset({
    'util', 'utils', 'utilities', 'fixture', 'fixtures', 'helper', 'helpers', 'lib', 'library',
    'data', 'common', 'support', 'mock', 'mocks', 'fake', 'fakes', 'stub', 'stubs', 'doubles',
})
_LOOSE_TEST_DEF_RE = re.compile(r'^\s*(?:async\s+)?def\s+test\w*\s*\(', re.MULTILINE)
_LOOSE_TEST_CLASS_RE = re.compile(r'^class\s+\w+\(.*(?:TestCase|absltest)\b', re.MULTILINE)


def _parse(text: str) -> ast.Module | None:
    """Syntax tree of a mined file (parsed, never executed); None if this Python cannot parse it."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def is_test_module(text: str) -> bool:
    """True when the file defines tests: a class with test* methods and either
    a TestCase-like base or the pytest shape (named Test* / *Test, no __init__,
    in a module importing pytest), or a module-level test_* function that
    asserts or lives in a module importing pytest."""
    tree = _parse(text)
    if tree is None:
        return bool(_LOOSE_TEST_CLASS_RE.search(text) and _LOOSE_TEST_DEF_RE.search(text))
    imports_pytest = any(
        (isinstance(n, ast.Import) and any(a.name.split('.')[0] == 'pytest' for a in n.names))
        or (isinstance(n, ast.ImportFrom) and (n.module or '').split('.')[0] == 'pytest')
        for n in tree.body)
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [i.name for i in node.body if isinstance(i, funcs)]
            if not any(name.startswith('test') for name in methods):
                continue
            if any(_TEST_BASE_RE.search(ast.unparse(b)) for b in node.bases):
                return True
            if (imports_pytest and '__init__' not in methods
                    and (node.name.startswith('Test') or node.name.endswith('Test'))):
                return True
        elif isinstance(node, funcs) and node.name.startswith('test_'):
            if imports_pytest or any(isinstance(n, ast.Assert) for n in ast.walk(node)):
                return True
    return False


def protected_role(path: str, text: str) -> str:
    """'test', 'support' or 'source' for a scorer-protected .py file (see above)."""
    p = PurePosixPath(path)
    name = p.name
    if name in ('conftest.py', '__init__.py'):
        return 'support'
    in_test_dir = bool(PROTECTED_DIR_PARTS & {part.lower() for part in p.parts[:-1]})
    if in_test_dir:  # everything below tests/ is test code; it only matters whether it holds tests
        return 'test' if is_test_module(text) or _LOOSE_TEST_DEF_RE.search(text) else 'support'
    if is_test_module(text):
        return 'test'
    stem = name[:-len('.py')]
    core = stem[len('test_'):] if stem.startswith('test_') else stem[:-len('_test')]
    if _SUPPORT_WORDS & set(core.lower().split('_')):
        return 'support'
    return 'source'


def raises_on_import(text: str) -> bool:
    """A module-level `raise`: pytest cannot collect the file, and the scorer
    passes every .py file of test_patch (except conftest.py) to pytest."""
    tree = _parse(text)
    if tree is None:
        return bool(re.search(r'^raise\b', text, re.MULTILINE))
    return any(isinstance(n, ast.Raise) for n in tree.body)


# Tests that need a live service, credentials or a running daemon.  In the
# scorer's sandbox they fail or are skipped, and a skipped new test fails the
# task ("Required test node did not pass").
_LIVE_PATH_RE = re.compile(
    r'(?:^|[/_.\-])(?:integration|integ|live|e2e|end_to_end|endtoend|smoke)(?:[/_.\-]|$)', re.IGNORECASE)
_LIVE_MARK_RE = re.compile(r'pytest\.mark\.(?:integration|live|network|e2e|online|external)\b')


# Build, packaging, dependency and test-runner configuration.  A commit that
# touches any of these changes the environment, not just the code.
BUILD_NAMES = frozenset({
    'pyproject.toml', 'setup.py', 'setup.cfg', 'manifest.in',
    'build', 'build.bazel', 'workspace', 'workspace.bazel', 'workspace.bzlmod',
    'module.bazel', 'module.bazel.lock', '.bazelrc', '.bazelversion',
    'cmakelists.txt', 'makefile', 'meson.build', 'build.gn', 'dockerfile',
    'pipfile', 'pipfile.lock', 'poetry.lock', 'uv.lock', 'pdm.lock',
    'tox.ini', 'pytest.ini', '.pytest.ini', 'noxfile.py', 'conda.yaml',
    'environment.yml', 'environment.yaml', 'package.json', 'package-lock.json',
})
BUILD_SUFFIXES = ('.bzl', '.bazel', '.gn', '.gni', '.cmake', '.lock')
_REQUIREMENTS_RE = re.compile(r'^(requirements|constraints)[\w.\-]*\.(txt|in)$')


def is_build_file(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    if name in BUILD_NAMES or name.endswith(BUILD_SUFFIXES):
        return True
    if _REQUIREMENTS_RE.match(name):
        return True
    # requirements/dev.txt, requirements/test.in ...
    parts = [part.lower() for part in PurePosixPath(path).parts[:-1]]
    return 'requirements' in parts and name.endswith(('.txt', '.in'))


DOC_EXTS = ('.md', '.rst', '.mdx', '.markdown', '.ipynb')
DOC_STEMS = ('changelog', 'changes', 'history', 'news', 'release_notes',
             'releasenotes', 'readme', 'authors', 'contributors',
             'contributing', 'license', 'licence', 'notice', 'citation',
             'code_of_conduct', 'security', 'codeowners')


# Developer-tool configuration that neither the code nor its tests read.
DEV_TOOL_NAMES = frozenset({
    '.gitignore', '.gitattributes', '.pylintrc', 'pylintrc', '.editorconfig',
    '.style.yapf', '.flake8', '.pre-commit-config.yaml', 'mypy.ini', '.mypy.ini',
    'pyrightconfig.json', 'pyrefly.toml', '.clang-format',
})


def is_doc_file(path: str) -> bool:
    """Documentation, type stubs and developer-tool configuration: nothing the
    code or its tests load at run time.  Left out of both patches, never a
    reason to reject."""
    name = PurePosixPath(path).name.lower()
    if name.endswith(DOC_EXTS) or name.endswith('.pyi') or name == 'py.typed':
        return True
    if name in DEV_TOOL_NAMES:
        return True
    stem, _, ext = name.partition('.')
    return stem in DOC_STEMS and ext in ('', 'txt', 'cff')


_WEIRD_PATH_RE = re.compile(r'[\x00-\x1f\x7f"\\]')

# --------------------------------------------------------------------------
# Commit message handling
# --------------------------------------------------------------------------

_TRAILER_RE = re.compile(
    r'^\s*(?:'
    r'(?:PiperOrigin-RevId|GitOrigin-RevId|Change-Id|Co-authored-by|'
    r'Signed-off-by|Reviewed-by|Reviewed-on|Tested-by|Acked-by)\s*:'
    r'|(?:FUTURE_)?COPYBARA_[A-Z0-9_]+\s*[:=]'
    r')',
    re.IGNORECASE,
)
_REVID_RE = re.compile(r'^\s*PiperOrigin-RevId:\s*(\d+)\s*$', re.MULTILINE)
_PR_SUFFIX_RE = re.compile(r'\s*\(#\d+\)\s*$')
# Copybara wraps an imported GitHub pull request as
#   "Copybara import of the project:" / "--" / "<sha> by <author> <mail>:" / message
_COPYBARA_IMPORT_RE = re.compile(r'^\s*copybara import of the project:?\s*$', re.IGNORECASE)
_COPYBARA_BY_RE = re.compile(r'^[0-9a-f]{7,40} by .+:\s*$')
_RULE_RE = re.compile(r'^\s*-{5,}\s*$')


def clean_message(raw: str) -> tuple[str, str]:
    """Returns (subject, cleaned message): subject, blank line, body; trailers removed."""
    lines = [ln.rstrip() for ln in raw.replace('\r\n', '\n').replace('\r', '\n').split('\n')]
    lines = [ln for ln in lines if not _TRAILER_RE.match(ln)]
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and _COPYBARA_IMPORT_RE.match(lines[0]):  # unwrap to the imported message(s)
        lines = [ln for ln in lines[1:] if ln.strip() != '--' and not _COPYBARA_BY_RE.match(ln)]
        while lines and not lines[0].strip():
            lines.pop(0)
    if not lines:
        return '', ''
    subject = _PR_SUFFIX_RE.sub('', lines[0].strip())
    body_lines = lines[1:]
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    # GitHub's squash merge puts "---------" between the message and its
    # Co-authored-by trailers; with the trailers gone the rule is left dangling.
    while body_lines and (not body_lines[-1].strip() or _RULE_RE.match(body_lines[-1])):
        body_lines.pop()
    body: list[str] = []
    for ln in body_lines:  # collapse runs of blank lines
        if not ln.strip() and body and not body[-1].strip():
            continue
        body.append(ln)
    text = subject if not body else subject + '\n\n' + '\n'.join(body)
    return subject, text


# Subjects of bulk, automated or content-free changes.  Matched against the
# cleaned subject, case-insensitively.
_BULK_PATTERNS = [
    # scrubbed or placeholder descriptions
    r'^internal(\s+(change|changes|cleanup|clean-up|refactor(ing)?|update|updates|fix|fixes))?\b[\s.:]*$',
    r'^internal (change|cleanup|update)s?[.:]',
    r'^no public description',
    r'^code update',
    r'^(copybara|project) import',
    r'^export of internal',
    r'^sync(ing)? (with|from|to) ',
    r'^initial (commit|import|export|release)',
    # automation
    r'^\[?automated\b',
    r'^auto[- ]?(generated|update|updated|format|formatted|roll|merge|commit)',
    r'\bautomated (code )?(change|rollback|refactoring|cleanup|commit)',
    r'\blsc\b',
    r'^(build|chore|ci)\(deps',
    r'dependabot',
    # version bumps and releases
    r'^(chore: |chore\(release\): )?(bump|increase|increment|incrementing|update|updating|upgrade|set|advance)( the| package| library)? versions?\b',
    r'^(chore: |chore\(release\): )?version (bump|update|increment)',
    r'^(chore: )?bump(ed|ing)? (to )?v?\d',
    r'^(chore: )?(prepare|preparing|cut|cutting) (for )?(a |the )?(new )?release',
    r'^(chore: )?release (of )?(v?\d|version|notes|candidate)',
    r'^v?\d+\.\d+(\.\d+)?([.\-]?\w+)?\s*$',
    # dependency updates
    r'^(bump|upgrade|update|pin|unpin|updating|upgrading) [\w.\-\[\]`/@]+ (requirement |dependency )?(from|to) [<>=~!]*v?\d',
    r'^(bump|upgrade|update|pin|unpin|relax|loosen|tighten) (the )?(dependenc|requirement|deps\b|github[- ]actions)',
    r'^update (requirements|dependencies)',
    # lint / formatting / typing sweeps
    r'^(chore: |style: )?(fix(ed|es|ing)?|appl(y|ied|ying)|run|ran|address(ed|ing)?|resolve[ds]?|clean(ed)? up|silence[ds]?|suppress(ed|es|ing)?)( some| all| the| new| more| remaining)? (lint|linter|linting|pylint|pyink|pyformat|yapf|isort|ruff|flake8|pytype|pyrefly|mypy|pyright|type[- ]?check(er|ing)?)\b',
    r'^(chore: |style: )?(fix(ed|es|ing)?|appl(y|ied|ying)) (code )?(format|formatting)( issues?| errors?| fix(es)?| nits?| only| changes?)?[\s.]*$',
    r'^(chore: |style: )?(lint|linter|linting|reformat|reformatted|reformated|pyink|pyformat|yapf|isort)\b',
    r'\b(pytype|pyrefly|mypy|pyright)\b.*\b(suppression|suppressions|ignore|ignores|disable|errors?|findings|warnings)\b',
    r'\b(type|lint) suppressions?\b',
    r'^(add|added|adding|fix|fixed|fixing|update|updated|improve|improved|more|complete)( some| missing| more| the)? (type annotations?|pytype annotations?|type ?hints?|typing|typings)\b',
    r'^(chore: |style: )?(formatting|whitespace|style) (fix|fixes|only|change|changes|cleanup)\b',
    r'^(mechanical |bulk |mass |repo-?wide |codebase-?wide )',
    r'^replace unicode escaped',
    r'^break long urls',
    r'^(fix|fixed|fixes|fixing|correct|corrected)( a| some| minor| several)? (typo|typos|spelling|grammar)\b',
    # reverts and rollbacks
    r'^(revert|reverts|reverting|rollback|roll back|rolling back|rollforward|roll forward|rolling forward|reland|re-land|unrevert)\b',
    r'^"?revert\b',
    # merges written as ordinary commits
    r'^merge (branch|pull request|remote|tag|commit)\b',
]
_BULK_RE = re.compile('|'.join('(?:%s)' % p for p in _BULK_PATTERNS), re.IGNORECASE)
# A rename is a task when it is local, a sweep when it fans out.
_RENAME_RE = re.compile(r'^(rename|renamed|renaming)\b', re.IGNORECASE)
RENAME_SWEEP_MIN_FILES = 4


def bulk_reason(subject: str, n_source_files: int) -> str:
    m = _BULK_RE.search(subject)
    if m:
        return 'subject matches /%s/' % m.group(0)[:40]
    if _RENAME_RE.match(subject) and n_source_files >= RENAME_SWEEP_MIN_FILES:
        return 'rename over %d source files' % n_source_files
    return ''


# Subjects that say the commit exists to add tests or coverage.  Its source
# change is incidental, so the new tests usually pass without it.
_TEST_INTENT_RE = re.compile(
    r'^(?:[\w./\-\[\]() ]{1,40}: )?'
    r'(?:add|adds|added|adding|improve|improves|improved|improving|increase|increases|increased|increasing|'
    r'extend|extends|extended|extending|expand|expands|expanded|expanding|more|additional|write|wrote|writing)'
    r'(?: an?| the| some| more| additional| missing| new| unit| integration| regression| minor| further| basic| first)*'
    r' (?:tests?|test coverage|code coverage|coverage|test cases?|unit ?tests?|unittests?)'
    r'(?=\s*(?:$|[.,;:(]|(?:for|to|of|in|on|and|around|covering|that|which|when|where|with)\b))'
    r'|^[\w./\-]*tests?\.py\s*:'
    r'|^tests?(?:\([^)]*\))?:',
    re.IGNORECASE,
)


# --------------------------------------------------------------------------
# git plumbing
# --------------------------------------------------------------------------

_GIT_ENV = dict(os.environ, GIT_TERMINAL_PROMPT='0', LC_ALL='C', GIT_OPTIONAL_LOCKS='0')
# Explicit so that no user or system git configuration can change the diff text.
_DIFF_FLAGS = [
    '--no-renames', '--full-index', '--no-color', '--no-ext-diff', '--no-textconv',
    '-U3', '--inter-hunk-context=0', '--diff-algorithm=myers', '--indent-heuristic',
    '--src-prefix=a/', '--dst-prefix=b/',
]
_GIT_CONFIG = ['-c', 'core.quotepath=off', '-c', 'diff.suppressBlankEmpty=false',
               '-c', 'core.autocrlf=false']


class GitError(RuntimeError):
    pass


def git(repo_dir: Path | None, *args: str, retries: int = 0) -> bytes:
    cmd = ['git']
    if repo_dir is not None:
        cmd += ['-C', str(repo_dir)]
    cmd += _GIT_CONFIG + list(args)
    last = ''
    for attempt in range(retries + 1):
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_GIT_ENV)
        if proc.returncode == 0:
            return proc.stdout
        last = proc.stderr.decode('utf-8', 'replace').strip()
        if attempt < retries:
            time.sleep(2 * (attempt + 1))
    raise GitError('git %s failed: %s' % (' '.join(args[:3]), last[-400:]))


def clone_dir_for(work: Path, repo: str) -> Path:
    return work / repo.replace('/', '__')


def ensure_clone(work: Path, repo: str, fetch: bool) -> Path:
    """Blob-less partial clone without a checkout; an existing clone is reused."""
    dest = clone_dir_for(work, repo)
    if (dest / '.git').exists() or (dest / 'HEAD').exists():
        if fetch:
            git(dest, 'fetch', '--quiet', '--filter=blob:none', 'origin', retries=2)
        return dest
    work.mkdir(parents=True, exist_ok=True)
    git(None, 'clone', '--quiet', '--filter=blob:none', '--no-checkout', '--single-branch',
        'https://github.com/%s.git' % repo, str(dest), retries=2)
    return dest


def default_tip(repo_dir: Path) -> str:
    """Commit at the tip of the default branch (origin/HEAD, else HEAD)."""
    for ref in ('refs/remotes/origin/HEAD', 'HEAD'):
        try:
            return git(repo_dir, 'rev-parse', '--verify', '--quiet', ref + '^{commit}').decode().strip()
        except GitError:
            continue
    raise GitError('no default branch in %s' % repo_dir)


def _day_start(date: str) -> str:
    """A bare YYYY-MM-DD means 00:00 UTC; git alone would use the current time of day."""
    return date + 'T00:00:00Z' if re.fullmatch(r'\d{4}-\d{2}-\d{2}', date) else date


def branch_topology(repo_dir: Path, tip: str, since: str) -> tuple[set[str], set[str]]:
    """Returns (commits on the first-parent line of the default branch, commits
    that are the only non-merge commit of a pull request merged into it).

    Everything else `git log` reaches is one step of a multi-commit pull
    request branch: its parent is a half-finished state and its message a
    review-round note ("address comments", "rename x (nit)"), not the
    description of the change the branch received."""
    chain = set(git(repo_dir, 'rev-list', '--first-parent', tip).decode().split())
    out = git(repo_dir, 'rev-list', '--first-parent', '--merges', '--parents',
              '--since=' + _day_start(since), tip).decode()
    single: set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        members = git(repo_dir, 'rev-list', '--no-merges', '%s..%s' % (parts[1], parts[0])).decode().split()
        if len(members) == 1:
            single.add(members[0])
    return chain, single


def blob_text(repo_dir: Path, sha: str, path: str) -> str:
    """Content of a file at a commit (already local: the diff needed it)."""
    return git(repo_dir, 'cat-file', 'blob', '%s:%s' % (sha, path), retries=2).decode('utf-8', 'replace')


def walk_commits(repo_dir: Path, tip: str, since: str, until: str | None):
    """Yields (sha, parents, committer_ts, raw_message, [(status, path)]) newest first."""
    args = ['log', '--no-merges', '--since=' + _day_start(since)]
    if until:
        args.append('--until=' + _day_start(until))
    args += ['--no-renames', '--name-status', '-z', '--format=%x01%H%x00%P%x00%ct%x00%B%x02', tip]
    out = git(repo_dir, *args).decode('utf-8', 'replace')
    for chunk in out.split('\x01')[1:]:
        head, _, tail = chunk.partition('\x02')
        sha, parents, ts, message = head.split('\x00', 3)
        tokens = tail.lstrip('\x00\n').split('\x00')
        files = []
        for i in range(0, len(tokens) - 1, 2):
            status, path = tokens[i].strip(), tokens[i + 1]
            if status and path:
                files.append((status[0], path))
        yield sha, parents.split(), int(ts), message, files


def split_diff(diff_text: str) -> list[tuple[str, str]]:
    """Splits `git diff --no-renames` output into (path, section) pairs."""
    sections: list[tuple[str, str]] = []
    current: list[str] = []
    path = ''
    for line in diff_text.splitlines(keepends=True):
        if line.startswith('diff --git '):
            if current:
                sections.append((path, ''.join(current)))
            rest = line[len('diff --git '):].rstrip('\r\n')
            n = (len(rest) - 5) // 2  # "a/<p> b/<p>" without renames
            path = rest[2:2 + n]
            if rest != 'a/%s b/%s' % (path, path):
                raise ValueError('unparseable diff header: %r' % line)
            current = [line]
        elif current:
            current.append(line)
    if current:
        sections.append((path, ''.join(current)))
    return sections


_SPECIAL_SECTION_RE = re.compile(
    r'^(?:Binary files .* differ|GIT binary patch|(?:new file|deleted file|old|new) mode (?:120000|160000))',
    re.MULTILINE,
)
_TEST_DEF_RE = re.compile(r'^\s*(?:async\s+)?def\s+(test\w*)\s*\(')


def section_changes(section: str) -> tuple[list[str], list[str]]:
    """Returns (added lines, deleted lines) of one file section, markers stripped."""
    added: list[str] = []
    deleted: list[str] = []
    in_hunks = False
    for line in section.split('\n'):
        if line.startswith('@@'):
            in_hunks = True
        elif in_hunks:
            if line.startswith('+'):
                added.append(line[1:])
            elif line.startswith('-'):
                deleted.append(line[1:])
    return added, deleted


def new_test_names(section: str) -> list[str]:
    """Test functions/methods defined on added lines and not on removed ones."""
    added, deleted = section_changes(section)
    gone = Counter(m.group(1) for m in map(_TEST_DEF_RE.match, deleted) if m)
    names = []
    for m in map(_TEST_DEF_RE.match, added):
        if not m:
            continue
        if gone[m.group(1)] > 0:  # moved or re-signed, not new
            gone[m.group(1)] -= 1
            continue
        names.append(m.group(1))
    return names


_NEW_DEF_RE = re.compile(r'^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)')


def unnamed_names(source_sections: dict[str, str], test_sections: list[str],
                  new_source_files: list[str], statement: str) -> list[str]:
    """Names the patch introduces (functions, classes, modules) that the new
    test code uses but the statement never mentions.  A solver has to guess
    such a name, so this marks statements that under-describe the task.  It is
    reported (audit column, report share); it never rejects a commit, because
    raw changelist descriptions on the leaderboard have the same weakness."""
    introduced: set[str] = set()
    for section in source_sections.values():
        added, deleted = section_changes(section)
        gone = {m.group(1) for m in map(_NEW_DEF_RE.match, deleted) if m}
        introduced |= {m.group(1) for m in map(_NEW_DEF_RE.match, added) if m} - gone
    introduced |= {PurePosixPath(p).stem for p in new_source_files}
    introduced = {n for n in introduced if len(n) >= 4 and not (n.startswith('__') and n.endswith('__'))}
    if not introduced:
        return []
    test_text = '\n'.join(line for s in test_sections for line in section_changes(s)[0])
    statement_low = statement.lower()

    def used(name: str) -> bool:
        n = re.escape(name)
        if re.search(r'\b(?:def|class)\s+%s\b' % n, test_text):
            return False  # the test defines its own
        # attribute access, import, or a direct call; not a keyword argument
        return bool(re.search(r'(?:\.|\bimport\s+)%s\b|(?<![\w.])%s\(' % (n, n), test_text))

    return sorted(n for n in introduced if used(n) and n.lower() not in statement_low)


def tests_beside_source(repo_dir: Path, sha: str, new_tests_by_file: dict[str, list[str]]) -> bool:
    """True when a changed test file lives beside the code it tests: it is
    named <m>_test.py or test_<m>.py, sits outside any tests/ test/ testing/
    directory, and either <m>.py exists next to it at the fix commit, or the
    file adds a test and its directory also holds an unprotected .py module.
    (The second clause is what keeps a protected-by-name source module such as
    mobly/base_test.py from counting as a test.)"""
    tree: set[str] | None = None
    for t, new_tests in new_tests_by_file.items():
        p = PurePosixPath(t)
        if PROTECTED_DIR_PARTS & {part.lower() for part in p.parts[:-1]}:
            continue
        name = p.name
        if name.endswith('_test.py'):
            module = name[:-len('_test.py')] + '.py'
        elif name.startswith('test_'):
            module = name[len('test_'):]
        else:
            continue
        if tree is None:
            tree = set(git(repo_dir, 'ls-tree', '-r', '--name-only', '-z', sha).decode('utf-8', 'replace').split('\x00'))
        if str(p.parent / module) in tree:
            return True
        if new_tests and any(
                PurePosixPath(q).parent == p.parent and q.endswith('.py') and not is_protected_test_or_config_path(q)
                for q in tree):
            return True
    return False


# --------------------------------------------------------------------------
# The filter funnel
# --------------------------------------------------------------------------

FUNNEL_STAGES = [
    ('root_commit', 'no parent to diff against'),
    ('pr_branch_step', 'one step of a multi-commit pull request branch (off the first-parent line)'),
    ('weird_path', 'a path needs quoting (control character, quote or backslash)'),
    ('no_source', 'no SOURCE (.py, not test/protected) file changed'),
    ('no_test_py', 'no TEST .py file added or modified'),
    ('build_file', 'touches build / packaging / dependency / runner config'),
    ('other_file', 'touches a non-documentation, non-Python file'),
    ('too_many_source_files', 'more than --max-source-files SOURCE files'),
    ('short_message', 'cleaned message shorter than --min-message-chars'),
    ('bulk_or_automated', 'bulk, automated, version, lint/typing sweep or revert'),
    ('test_only_intent', 'subject says the commit adds tests or coverage, not behaviour'),
    ('diff_error', 'git could not produce the diff (network?)'),
    ('binary_or_special', 'binary, symlink, submodule or non-UTF-8 content'),
    ('no_new_test', 'test diff adds no new "def test..."'),
    ('too_many_source_lines', 'more than --max-source-lines changed SOURCE lines'),
    ('protected_source', 'changes library source the scorer protects by name (test_*.py / *_test.py that is not a test)'),
    ('live_test', 'changes a live / integration test file (needs a service, credentials or a daemon)'),
    ('unrunnable_test_target', 'a .py file of the test diff raises at import, so pytest cannot collect it'),
    ('duplicate_statement', 'a newer kept commit of the repository has the same message (re-land or series)'),
]
KEPT = 'kept'


def instance_id_for(repo: str, sha: str) -> str:
    short = re.sub(r'[^a-z0-9]', '_', repo.split('/', 1)[-1].lower())
    return '%s_%s' % (short, sha[:8])


def evaluate_commit(repo: str, repo_dir: Path, commit, args,
                    topology: tuple[set[str], set[str]] | None = None) -> tuple[str, str, dict | None]:
    """Returns (stage that rejected the commit or 'kept', detail, record or None)."""
    sha, parents, ts, raw_message, files = commit
    if not parents:
        return 'root_commit', '', None
    if topology is not None and sha not in topology[0] and sha not in topology[1]:
        return 'pr_branch_step', '', None
    paths = [p for _, p in files]
    weird = [p for p in paths if _WEIRD_PATH_RE.search(p)]
    if weird:
        return 'weird_path', weird[0], None

    kinds = {p: classify(p) for p in paths}
    source_files = [p for p in paths if kinds[p] == 'SOURCE' and not is_build_file(p)]
    test_files = [p for p in paths if kinds[p] == 'TEST' and not is_build_file(p)]
    test_py = [p for s, p in files if kinds[p] == 'TEST' and p.endswith('.py') and s != 'D']
    if not source_files:
        return 'no_source', '', None
    if not test_py:
        return 'no_test_py', '', None
    build = [p for p in paths if is_build_file(p)]
    if build:
        return 'build_file', build[0], None
    other = [p for p in paths if kinds[p] == 'OTHER' and not is_doc_file(p)]
    if other:
        return 'other_file', other[0], None
    if len(source_files) > args.max_source_files:
        return 'too_many_source_files', str(len(source_files)), None

    subject, message = clean_message(raw_message)
    if len(message) < args.min_message_chars:
        return 'short_message', subject, None
    why = bulk_reason(subject, len(source_files))
    if why:
        return 'bulk_or_automated', why, None
    if _TEST_INTENT_RE.search(subject):
        return 'test_only_intent', subject, None

    base = parents[0]
    try:
        raw_diff = git(repo_dir, 'diff', *_DIFF_FLAGS, base, sha, retries=3)
    except GitError as err:
        return 'diff_error', str(err)[:200], None
    try:
        sections = split_diff(raw_diff.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as err:
        return 'binary_or_special', type(err).__name__, None

    wanted = set(source_files) | set(test_files)
    by_path = {p: s for p, s in sections if p in wanted}
    if set(by_path) != wanted:
        return 'binary_or_special', 'diff sections do not match the file list', None
    for p, s in by_path.items():
        if _SPECIAL_SECTION_RE.search(s.split('\n@@', 1)[0]):
            return 'binary_or_special', p, None

    new_tests_by_file = {p: new_test_names(by_path[p]) for p in test_py}
    new_tests = [n for names in new_tests_by_file.values() for n in names]
    if not new_tests:
        return 'no_new_test', '', None
    n_source_lines = 0
    for p in source_files:
        added, deleted = section_changes(by_path[p])
        n_source_lines += len(added) + len(deleted)
    if n_source_lines == 0:  # only an empty file or a mode change
        return 'no_source', 'source files changed without content', None
    if n_source_lines > args.max_source_lines:
        return 'too_many_source_lines', str(n_source_lines), None

    # What the changed protected files really are (content at the fix commit).
    texts = {p: blob_text(repo_dir, sha, p) for p in test_py}
    roles = {p: protected_role(p, texts[p]) for p in test_py}
    disguised = sorted(p for p, role in roles.items() if role == 'source')
    if disguised:
        return 'protected_source', disguised[0], None
    live = sorted(p for p in test_py if _LIVE_PATH_RE.search(p)
                  or any(_LIVE_MARK_RE.search(line) for line in section_changes(by_path[p])[0]))
    if live:
        return 'live_test', live[0], None
    broken = sorted(p for p in test_py if PurePosixPath(p).name != 'conftest.py' and raises_on_import(texts[p]))
    if broken:
        return 'unrunnable_test_target', broken[0], None
    new_tests_by_file = {p: names for p, names in new_tests_by_file.items() if roles[p] == 'test'}
    new_tests = [n for names in new_tests_by_file.values() for n in names]
    if not new_tests:
        return 'no_new_test', 'only in test support files', None

    order = [p for p, _ in sections]  # git's (sorted) order
    status = {p: s for s, p in files}
    revid = _REVID_RE.search(raw_message)
    record = {
        'instance_id': instance_id_for(repo, sha),
        'repo': repo,
        'base_commit': base,
        'merge_commit': sha,
        'problem_statement': message,
        'patch': ''.join(by_path[p] for p in order if p in set(source_files)),
        'test_patch': ''.join(by_path[p] for p in order if p in set(test_files)),
        'hints_text': '',
        'created_at': datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'meta': {
            'subject': subject,
            'n_source_files': len(source_files),
            'n_source_lines': n_source_lines,
            'source_files': sorted(source_files),
            'test_files': sorted(test_files),
            'new_source_files': sorted(p for p in source_files if status[p] == 'A'),
            'new_test_files': sorted(p for p in test_files if status[p] == 'A'),
            'n_new_tests': len(new_tests),
            'tests_beside_source': tests_beside_source(repo_dir, sha, new_tests_by_file),
            'revid': revid.group(1) if revid else '',
            'statement_chars': len(message),
        },
    }
    unnamed = unnamed_names({p: by_path[p] for p in source_files}, [by_path[p] for p in test_py],
                            record['meta']['new_source_files'], message)
    return KEPT, 'unnamed=' + ','.join(unnamed) if unnamed else '', record


def read_repos(path: Path) -> list[str]:
    repos: list[str] = []
    for line in path.read_text(encoding='utf-8').splitlines():
        name = line.split('#', 1)[0].strip()
        if name and name not in repos:
            if not re.fullmatch(r'[\w.\-]+/[\w.\-]+', name):
                raise SystemExit('bad repository line in %s: %r' % (path, line))
            repos.append(name)
    return repos


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

BUCKETS = [(1, 5), (6, 20), (21, 60), (61, 250)]


def funnel_rows(funnels: dict[str, Counter]) -> tuple[list[str], list[list[str]]]:
    stages = [s for s, _ in FUNNEL_STAGES]
    header = ['repository', 'seen'] + stages + [KEPT]
    rows = []
    total: Counter = Counter()
    for repo, c in funnels.items():
        total.update(c)
        rows.append([repo, str(sum(c.values()))] + [str(c[s]) for s in stages] + [str(c[KEPT])])
    rows.append(['TOTAL', str(sum(total.values()))] + [str(total[s]) for s in stages] + [str(total[KEPT])])
    return header, rows


def print_funnel(funnels: dict[str, Counter]) -> None:
    header, rows = funnel_rows(funnels)
    short = {'too_many_source_files': 'src_files>max', 'too_many_source_lines': 'src_lines>max',
             'bulk_or_automated': 'bulk/auto', 'binary_or_special': 'binary',
             'duplicate_statement': 'dup_msg', 'test_only_intent': 'test_intent',
             'pr_branch_step': 'pr_step', 'protected_source': 'prot_src',
             'unrunnable_test_target': 'bad_target'}
    header = [short.get(h, h) for h in header]
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    for row in [header] + rows:
        print('  '.join(cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i]) for i, cell in enumerate(row)))


def pct(n: int, d: int) -> str:
    return '%d (%.0f%%)' % (n, 100.0 * n / d) if d else '0'


def write_report(path: Path, args, tips: dict[str, str], funnels: dict[str, Counter],
                 records: list[dict], other_exts: Counter, errors: dict[str, str],
                 unnamed: dict[str, list[str]]) -> None:
    out: list[str] = []
    out.append('# OOD proxy candidates: mining report')
    out.append('')
    out.append('Written by `tools/ood_mine.py`. Window: commits since %s%s; limits: at most %d source files, '
               '%d changed source lines, message of at least %d characters.' % (
                   args.since, ' until ' + args.until if args.until else '', args.max_source_files,
                   args.max_source_lines, args.min_message_chars))
    out.append('')
    out.append('Candidates written: **%d** from %d repositories (%d repositories listed).' % (
        len(records), len({r['repo'] for r in records}), len(funnels) + len(errors)))
    out.append('')
    out.append('Paths are classified with the scorer\'s protected-path rule (TEST: `test_*.py`, `*_test.py`, '
               '`conftest.py`, any `.py` under a `tests/`, `test/` or `testing/` directory, runner config); '
               'every other `.py` file is SOURCE; the rest is OTHER. Documentation, `.pyi` stubs and '
               'developer-tool configuration are ignored and left out of both patches. `patch` holds the '
               'SOURCE sections and `test_patch` the TEST sections of `git diff base_commit merge_commit` '
               '(no rename detection, full index lines). A commit is dropped when a protected file it '
               'changes is library source rather than test code (`protected_source`), when it changes a '
               'live / integration test file (`live_test`) or when a file of its test diff raises at import '
               '(`unrunnable_test_target`): the scorer hands every `.py` file of `test_patch` to pytest and '
               'fails the task on any error or on a skipped new test. Nothing here was executed: whether '
               'the new tests fail before the patch and pass after it is for the rig to establish.')
    out.append('')
    out.append('## Funnel per repository')
    out.append('')
    out.append('Each commit is counted once, at the first filter it fails, in the column order below.')
    out.append('')
    header, rows = funnel_rows(funnels)
    out.append('| ' + ' | '.join(header) + ' |')
    out.append('|' + '|'.join(['---'] + ['---:'] * (len(header) - 1)) + '|')
    for row in rows:
        out.append('| ' + ' | '.join(row) + ' |')
    out.append('')
    for stage, meaning in FUNNEL_STAGES:
        out.append('- `%s`: %s' % (stage, meaning))
    out.append('')
    if errors:
        out.append('Repositories that could not be mined:')
        out.append('')
        for repo, err in errors.items():
            out.append('- %s: %s' % (repo, err))
        out.append('')
    out.append('Default-branch tips mined:')
    out.append('')
    for repo, tip in tips.items():
        out.append('- %s @ %s' % (repo, tip))
    out.append('')

    n = len(records)
    out.append('## Size of the source change (added + deleted source lines)')
    out.append('')
    out.append('| n_source_lines | candidates |')
    out.append('|---|---:|')
    for lo, hi in BUCKETS:
        k = sum(1 for r in records if lo <= r['meta']['n_source_lines'] <= hi)
        out.append('| %d-%d | %s |' % (lo, hi, pct(k, n)))
    k = sum(1 for r in records if r['meta']['n_source_lines'] < 1)
    if k:
        out.append('| 0 | %s |' % pct(k, n))
    out.append('')
    out.append('## Shape')
    out.append('')
    out.append('- with at least one new source file: %s' % pct(sum(1 for r in records if r['meta']['new_source_files']), n))
    out.append('- with at least one new test file: %s' % pct(sum(1 for r in records if r['meta']['new_test_files']), n))
    out.append('- tests_beside_source: %s' % pct(sum(1 for r in records if r['meta']['tests_beside_source']), n))
    out.append('- with a PiperOrigin-RevId: %s' % pct(sum(1 for r in records if r['meta']['revid']), n))
    out.append('- single source file: %s' % pct(sum(1 for r in records if r['meta']['n_source_files'] == 1), n))
    out.append('- new tests call or import a function, class or module that the patch introduces and the '
               'statement never mentions (text heuristic for an under-described task, not a filter; '
               'listed per commit as `unnamed=` in the --audit file): %s' % pct(
                   sum(1 for r in records if unnamed.get(r['instance_id'])), n))
    out.append('')
    out.append('| repository | kept | tests beside source | new source file | with RevId | unnamed name | median source lines |')
    out.append('|---|---:|---:|---:|---:|---:|---:|')
    for repo in funnels:
        rs = [r for r in records if r['repo'] == repo]
        if not rs:
            continue
        lines = sorted(r['meta']['n_source_lines'] for r in rs)
        out.append('| %s | %d | %d | %d | %d | %d | %d |' % (
            repo, len(rs), sum(1 for r in rs if r['meta']['tests_beside_source']),
            sum(1 for r in rs if r['meta']['new_source_files']),
            sum(1 for r in rs if r['meta']['revid']),
            sum(1 for r in rs if unnamed.get(r['instance_id'])), lines[len(lines) // 2]))
    out.append('')
    if other_exts:
        out.append('## What `other_file` rejected (first offending file per commit, by extension)')
        out.append('')
        out.append(', '.join('`%s` %d' % (ext or '(none)', k) for ext, k in other_exts.most_common(25)))
        out.append('')
    out.append('## Ten random candidates (seed %d)' % args.seed)
    out.append('')
    rng = random.Random(args.seed)
    for r in rng.sample(records, min(10, n)):
        m = r['meta']
        out.append('### %s' % r['instance_id'])
        out.append('')
        out.append('- repo: %s, fix commit %s, %s' % (r['repo'], r['merge_commit'][:12], r['created_at']))
        out.append('- subject: %s' % m['subject'])
        out.append('- source (%d files, %d lines): %s' % (m['n_source_files'], m['n_source_lines'], ', '.join(m['source_files'])))
        out.append('- tests (%d new test functions): %s' % (m['n_new_tests'], ', '.join(m['test_files'])))
        out.append('- new source files: %s; tests beside source: %s' % (
            ', '.join(m['new_source_files']) or 'none', 'yes' if m['tests_beside_source'] else 'no'))
        if unnamed.get(r['instance_id']):
            out.append('- names the tests need that the statement never mentions: %s' % ', '.join(unnamed[r['instance_id']]))
        out.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(out) + '\n', encoding='utf-8', newline='\n')


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--repos-file', required=True, type=Path, help="one owner/name per line, '#' comments")
    ap.add_argument('--since', default='2025-02-01', help='only commits committed on or after this date')
    ap.add_argument('--until', default=None, help='only commits committed before this date (pins the window)')
    ap.add_argument('--work', required=True, type=Path, help='directory holding the clones')
    ap.add_argument('--out', required=True, type=Path, help='candidates JSONL to write')
    ap.add_argument('--report', type=Path, default=None, help='markdown report to write')
    ap.add_argument('--audit', type=Path, default=None, help='TSV with the verdict for every commit seen')
    ap.add_argument('--only', action='append', default=[], help='mine just this owner/name (repeatable)')
    ap.add_argument('--fetch', action='store_true', help='fetch existing clones before mining')
    ap.add_argument('--max-source-files', type=int, default=8)
    ap.add_argument('--max-source-lines', type=int, default=250)
    ap.add_argument('--min-message-chars', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0, help='seed for the report examples')
    args = ap.parse_args(argv)

    repos = read_repos(args.repos_file)
    if args.only:
        missing = [r for r in args.only if r not in repos]
        if missing:
            raise SystemExit('--only names not in %s: %s' % (args.repos_file, ', '.join(missing)))
        repos = [r for r in repos if r in args.only]

    funnels: dict[str, Counter] = {}
    tips: dict[str, str] = {}
    errors: dict[str, str] = {}
    records: list[dict] = []
    other_exts: Counter = Counter()
    unnamed: dict[str, list[str]] = {}
    audit_rows: list[str] = []
    for repo in repos:
        started = time.time()
        try:
            repo_dir = ensure_clone(args.work, repo, args.fetch)
            tip = default_tip(repo_dir)
            commits = list(walk_commits(repo_dir, tip, args.since, args.until))
            topology = branch_topology(repo_dir, tip, args.since)
        except GitError as err:
            errors[repo] = str(err)
            print('[%s] FAILED: %s' % (repo, err), file=sys.stderr, flush=True)
            continue
        tips[repo] = tip
        funnel: Counter = Counter()
        statements: dict[str, str] = {}
        for commit in commits:  # newest first
            stage, detail, record = evaluate_commit(repo, repo_dir, commit, args, topology)
            if record is not None:
                newer = statements.setdefault(record['problem_statement'], record['merge_commit'])
                if newer != record['merge_commit']:
                    stage, detail, record = 'duplicate_statement', 'same message as ' + newer[:12], None
            funnel[stage] += 1
            if stage == 'other_file':
                other_exts[PurePosixPath(detail).suffix.lower()] += 1
            if record is not None:
                records.append(record)
                if detail.startswith('unnamed='):
                    unnamed[record['instance_id']] = detail[len('unnamed='):].split(',')
            if args.audit:
                subject = clean_message(commit[3])[0].replace('\t', ' ')
                audit_rows.append('\t'.join([repo, commit[0], stage, detail.replace('\t', ' ').replace('\n', ' '), subject]))
        funnels[repo] = funnel
        print('[%s] %d commits, %d kept (%.0fs)' % (repo, len(commits), funnel[KEPT], time.time() - started),
              file=sys.stderr, flush=True)

    ids = Counter(r['instance_id'] for r in records)
    dupes = [i for i, k in ids.items() if k > 1]
    if dupes:
        raise SystemExit('duplicate instance ids: %s' % ', '.join(dupes[:5]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', encoding='utf-8', newline='\n') as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + '\n')
    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        with open(args.audit, 'w', encoding='utf-8', newline='\n') as fh:
            fh.write('repo\tcommit\tverdict\tdetail\tsubject\n')
            fh.write('\n'.join(audit_rows) + ('\n' if audit_rows else ''))
    if args.report:
        write_report(args.report, args, tips, funnels, records, other_exts, errors, unnamed)

    print_funnel(funnels)
    print('wrote %d candidates to %s' % (len(records), args.out))
    if errors:
        print('repositories that failed: %s' % ', '.join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
