"""Locate names, messages or paths in the repository in one call.

usage: locate.py TERM [TERM ...]

For each term: where it is defined (with the code), where the source uses it, and which tests mention it
(with the first test that does). Read-only. Output is capped so it fits in one tool result.
"""
import os
import re
import subprocess
import sys

CAP_TOTAL = 9000
CAP_DEF_LINES = 40
TESTISH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|conftest\.py$")


def workspace():
    for cand in (os.environ.get("PWD"), "/workspace"):
        if cand and os.path.isdir(os.path.join(cand, ".git")):
            return cand
    return os.environ.get("PWD") or "/workspace"


ROOT = workspace()
os.chdir(ROOT)
out = []
size = 0


def emit(s=""):
    global size
    if size >= CAP_TOTAL:
        return
    if size + len(s) > CAP_TOTAL:
        s = s[: CAP_TOTAL - size] + "\n[output cut at the size limit]"
    out.append(s)
    size += len(s) + 1


def grep(term, fixed=True):
    cmd = ["git", "grep", "-n", "-I"] + (["-F"] if fixed else ["-E"]) + ["-e", term, "--", "*.py"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return []
    hits = []
    for line in r.stdout.splitlines():
        m = re.match(r"([^:]+):(\d+):(.*)", line)
        if m:
            hits.append((m.group(1), int(m.group(2)), m.group(3)))
    return hits


def lines_of(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


def block(path, lineno):
    """The def/class block starting at lineno (1-based), up to CAP_DEF_LINES lines."""
    src = lines_of(path)
    if not src or lineno > len(src):
        return lineno, lineno, []
    first = src[lineno - 1]
    ind = len(first) - len(first.lstrip())
    start = lineno
    while start > 1 and src[start - 2].strip().startswith("@"):  # keep decorators
        start -= 1
    end = lineno
    for i in range(lineno, len(src)):
        s = src[i]
        if s.strip() and (len(s) - len(s.lstrip())) <= ind and not s.strip().startswith((")", "]", "}")):
            break
        end = i + 1
    end = min(end, start + CAP_DEF_LINES - 1)
    return start, end, src[start - 1: end]


def show(path, start, end, body):
    emit(f"--- {path}:{start}-{end}")
    for i, s in enumerate(body, start):
        emit(f"{i:5d}  {s}")


def locate(term):
    emit(f"=== {term!r}")
    if os.path.isfile(term):
        src = lines_of(term)
        emit(f"file exists, {len(src)} lines; its top-level names:")
        for i, s in enumerate(src, 1):
            if re.match(r"(async\s+)?def |class |[A-Z_][A-Z0-9_]+\s*=", s):
                emit(f"{i:5d}  {s[:120]}")
        return
    if "/" in term and term.endswith(".py"):
        d = os.path.dirname(term)
        emit("no such file yet")
        if os.path.isdir(d):
            emit(f"existing files in {d}/: " + ", ".join(sorted(f for f in os.listdir(d) if f.endswith(".py"))[:30]))
        return
    hits = grep(term)
    if not hits and "." in term and " " not in term:
        last = term.split(".")[-1]
        emit(f"not found as written; searching for {last!r}")
        hits = grep(last)
    if not hits:
        emit("not found in any .py file")
        return
    name = re.escape(term.split(".")[-1])
    defs = [h for h in hits if re.match(rf"\s*(async\s+def|def|class)\s+{name}\b|\s*{name}\s*[:=]", h[2])]
    src_hits = [h for h in hits if not TESTISH.search(h[0])]
    test_hits = [h for h in hits if TESTISH.search(h[0])]
    emit(f"{len(src_hits)} source lines and {len(test_hits)} test lines mention it")
    for path, ln, _ in [d for d in defs if not TESTISH.search(d[0])][:3]:
        s, e, body = block(path, ln)
        show(path, s, e, body)
    uses = [h for h in src_hits if h not in defs]
    if uses:
        emit("used in the source at:")
        for path, ln, text in uses[:12]:
            emit(f"  {path}:{ln}: {text.strip()[:110]}")
        if len(uses) > 12:
            emit(f"  ... {len(uses) - 12} more")
    if test_hits:
        files = {}
        for path, ln, _ in test_hits:
            files.setdefault(path, []).append(ln)
        emit("tests that mention it: " + ", ".join(f"{p} ({len(v)})" for p, v in list(files.items())[:6]))
        path, lns = next(iter(files.items()))
        src = lines_of(path)
        for back in range(lns[0], 0, -1):  # the test function around the first mention
            if re.match(r"\s*(async\s+)?def test", src[back - 1]):
                s, e, body = block(path, back)
                show(path, s, min(e, s + 24), body[:25])
                break


terms = [t for t in sys.argv[1:] if t != "--"]
if not terms:
    print("usage: locate.py TERM [TERM ...]  (names, messages or paths from the issue)")
    sys.exit(0)
terms = terms[:6]
for i, t in enumerate(terms):
    CAP_TOTAL = int(9000 * (i + 1) / len(terms))  # an even share of the output for each term
    locate(t)
print("\n".join(out))
