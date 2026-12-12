"""Locate names, messages or paths in the repository in one call.

usage: locate.py TERM [TERM ...]

For each term: where it is defined (with the code of the function or class), where the source uses it
(with the enclosing function), and which tests mention it (with the first test that does). Read-only.
Output is capped so it fits in one tool result.
"""
import os
import re
import subprocess
import sys

CAP = 9000
CAP_BLOCK_LINES = 45
TESTISH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|conftest\.py$")
NOISE = re.compile(r"(^|/)(docs|docs_src|examples?|benchmarks?|scripts)/")
DEF = re.compile(r"\s*(async\s+def|def|class)\s+(\w+)")
SEEN = ".git/locate_seen"  # per task: the rig shares /tmp between concurrent tasks


def workspace():
    for cand in (os.environ.get("PWD"), "/workspace"):
        if cand and os.path.isdir(os.path.join(cand, ".git")):
            return cand
    return os.environ.get("PWD") or "/workspace"


os.chdir(workspace())
out, size, limit = [], 0, CAP


def emit(s=""):
    global size
    if size >= limit:
        return
    if size + len(s) > limit:
        s = s[: max(0, limit - size)] + "\n[cut at the size limit]"
    out.append(s)
    size += len(s) + 1


def grep(term):
    try:
        r = subprocess.run(["git", "grep", "-n", "-I", "-F", "-e", term, "--", "*.py"],
                           capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return []
    hits = []
    for line in r.stdout.splitlines():
        m = re.match(r"([^:]+):(\d+):(.*)", line)
        if m:
            hits.append((m.group(1), int(m.group(2)), m.group(3)))
    return hits


_cache = {}


def lines_of(path):
    if path not in _cache:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                _cache[path] = f.read().splitlines()
        except OSError:
            _cache[path] = []
    return _cache[path]


def indent(s):
    return len(s) - len(s.lstrip())


def enclosing_def(path, lineno):
    """Line number of the innermost def/class that contains lineno (or lineno if it is one)."""
    src = lines_of(path)
    if not src or lineno > len(src):
        return None
    ind = indent(src[lineno - 1]) if src[lineno - 1].strip() else 10**6
    if DEF.match(src[lineno - 1]):
        return lineno
    for i in range(lineno - 1, 0, -1):
        s = src[i - 1]
        if s.strip() and DEF.match(s) and indent(s) < ind:
            return i
    return None


def block(path, lineno):
    src = lines_of(path)
    ind = indent(src[lineno - 1])
    start = lineno
    while start > 1 and src[start - 2].strip().startswith("@"):
        start -= 1
    end = lineno
    for i in range(lineno, len(src)):
        s = src[i]
        if s.strip() and indent(s) <= ind and not s.strip().startswith((")", "]", "}")):
            break
        end = i + 1
    while end > lineno and not src[end - 1].strip():
        end -= 1
    return start, min(end, start + CAP_BLOCK_LINES - 1)


def show(path, start, end, note=""):
    emit(f"--- {path}:{start}-{end}{note}")
    src = lines_of(path)
    for i in range(start, end + 1):
        emit(f"{i:5d}  {src[i - 1]}")


def where(path, lineno):
    d = enclosing_def(path, lineno)
    if d is None:
        return "module level"
    m = DEF.match(lines_of(path)[d - 1])
    return f"in {m.group(2)}()" if m and m.group(1) != "class" else f"in class {m.group(2)}" if m else ""


def locate(term, seen):
    emit(f"=== {term!r}")
    if term in seen:
        emit("already shown by an earlier locate call in this session; its output is above.")
        return
    if os.path.isfile(term):
        src = lines_of(term)
        emit(f"file exists, {len(src)} lines; its top-level and class-level names:")
        for i, s in enumerate(src, 1):
            if re.match(r"(\s{0,4})(async\s+def |def |class )|[A-Z_][A-Z0-9_]+\s*=", s):
                emit(f"{i:5d}  {s.rstrip()[:120]}")
        return
    if "/" in term and term.endswith(".py"):
        d = os.path.dirname(term)
        emit("no such file yet")
        if os.path.isdir(d):
            emit(f"existing files in {d}/: " + ", ".join(sorted(f for f in os.listdir(d) if f.endswith(".py"))[:30]))
        return
    hits = grep(term)
    if not hits and "." in term and " " not in term:
        term = term.split(".")[-1]
        emit(f"not found as written; searching for {term!r}")
        hits = grep(term)
    if not hits:
        emit("not found in any .py file")
        return
    name = term.split(".")[-1]
    src_hits = [h for h in hits if not TESTISH.search(h[0]) and not NOISE.search(h[0])]
    noise = [h for h in hits if not TESTISH.search(h[0]) and NOISE.search(h[0])]
    test_hits = [h for h in hits if TESTISH.search(h[0])]
    emit(f"{len(src_hits)} library lines, {len(test_hits)} test lines, {len(noise)} lines in docs/examples/scripts")
    # definitions first; for a parameter or attribute, the function or class that declares it
    shown = set()
    defs = [h for h in src_hits if re.match(rf"\s*(async\s+def|def|class)\s+{re.escape(name)}\b", h[2])]
    if not defs:
        defs = [h for h in src_hits if re.match(rf"\s*(self\.)?{re.escape(name)}\s*[:=]", h[2])]
    for path, ln, _ in defs[:3]:
        d = enclosing_def(path, ln)
        if d is None or (path, d) in shown:
            continue
        shown.add((path, d))
        s, e = block(path, d)
        show(path, s, e, "" if d == ln else f"  (contains line {ln})")
    uses = [h for h in src_hits if h not in defs]
    if uses:
        emit("used in the library at:")
        for path, ln, text in uses[:14]:
            emit(f"  {path}:{ln} {where(path, ln)}: {text.strip()[:100]}")
        if len(uses) > 14:
            emit(f"  ... {len(uses) - 14} more")
    if test_hits:
        files = {}
        for path, ln, _ in test_hits:
            files.setdefault(path, []).append(ln)
        emit("tests that mention it: " + ", ".join(f"{p} ({len(v)})" for p, v in list(files.items())[:6]))
        path, lns = next(iter(files.items()))
        d = enclosing_def(path, lns[0])
        if d:
            s, e = block(path, d)
            show(path, s, min(e, s + 24))


terms = [t for t in sys.argv[1:] if t != "--"][:6]
if not terms:
    print("usage: locate.py TERM [TERM ...]  (names, messages or paths from the issue)")
    sys.exit(0)
try:
    seen = set(open(SEEN, encoding="utf-8").read().splitlines())
except OSError:
    seen = set()
for i, t in enumerate(terms):
    limit = int(CAP * (i + 1) / len(terms))  # an even share of the output for each term
    locate(t, seen)
try:
    with open(SEEN, "a", encoding="utf-8") as f:
        f.write("\n".join(terms) + "\n")
except OSError:
    pass
print("\n".join(out))
