"""Replace a block of code in a workspace file, matched tolerantly.

Arguments (passed by run_skill_script as --name value pairs):
  --path  file path, relative to /workspace
  --old   the code to replace, copied from the file. If it is not found exactly, it is matched on its
          first and last lines, so lines in between may differ a little.
  --new   the replacement code
  --line  optional line number near the right spot, to choose between several matches

Prints OK with the changed lines numbered, or ERROR with what to do next. A Python edit that would
not compile is refused and the file is left unchanged.
"""

import difflib
import os
import re
import sys

WORKSPACE = "/workspace"
FLAGS = ("--path", "--old", "--new", "--line")
TOKEN = re.compile(r"==|!=|<=|>=|->|:=|\+=|-=|\*\*|//|[():\[\]{},><=+\-*/]|\w+|\S+")


def parse_args(argv):
    out = {}
    i = 0
    while i < len(argv):
        if argv[i] in FLAGS and i + 1 < len(argv):
            out[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            i += 1
    return out


def norm(s):
    return " ".join(s.split())


def indent_of(s):
    return len(s) - len(s.lstrip())


def min_indent(lines):
    vals = [indent_of(x) for x in lines if x.strip()]
    return min(vals) if vals else 0


def apply_indentation(lines, target):
    ref = min_indent(lines)
    return ["" if not x.strip() else target + x[ref:] for x in lines]


def place_block(lines, s, e, old_lines, new_lines):
    """New lines for window s..e, indented like the window (same rule as the harness)."""
    if not any(x.strip() for x in new_lines):
        return []
    window = [x for x in lines[s:e + 1] if x.strip()]
    base = min(window, key=indent_of) if window else lines[s]
    indent = re.match(r"^([ \t]*)", base).group(1)
    delta = max(0, min_indent(new_lines) - min_indent(old_lines))
    return apply_indentation(new_lines, indent + " " * delta)


def windows(lines, old_lines, key):
    n = len(old_lines)
    want = [key(x) for x in old_lines]
    return [i for i in range(len(lines) - n + 1) if [key(x) for x in lines[i:i + n]] == want]


def regex_spans(text, old):
    toks = TOKEN.findall(old)
    if not toks:
        return []
    parts = []
    for i, tok in enumerate(toks):
        if i:
            both_words = re.fullmatch(r"\w+", toks[i - 1]) and re.fullmatch(r"\w+", tok)
            parts.append(r"\s+" if both_words else r"\s*")
        parts.append(re.escape(tok))
    pat = "^([ \t]*)" + "".join(parts) + r"[ \t]*(?=\n|$)"
    try:
        return list(re.finditer(pat, text, flags=re.M))
    except re.error:
        return []


def nonblank_spans(lines, old_lines):
    want = [norm(x) for x in old_lines if norm(x)]
    idx = [i for i, x in enumerate(lines) if norm(x)]
    seq = [norm(lines[i]) for i in idx]
    k = len(want)
    return [(idx[j], idx[j + k - 1]) for j in range(len(seq) - k + 1) if seq[j:j + k] == want]


def tolerant_spans(lines, old_lines):
    want = [norm(x) for x in old_lines if norm(x)]
    k = len(want)
    if k <= 2:
        return []
    nl = [norm(x) for x in lines]
    idx = [i for i, x in enumerate(nl) if x]
    first, last = want[0], want[-1]
    starts = [i for i, x in enumerate(nl) if x == first]
    if not starts and len(first) >= 12:
        starts = [i for i, x in enumerate(nl) if x and (first in x or (len(x) >= 12 and x in first))]
    reach = max(2 * k + 8, k + 15)
    target = "\n".join(want)
    spans = []
    for s in starts:
        end = None
        for e in range(s + 1, min(len(lines), s + reach)):
            if nl[e] == last or (len(last) >= 12 and nl[e] and last in nl[e]):
                end, penalty = e, 0.0
                break
        if end is None:
            pos = [i for i in idx if i >= s][:k]
            if len(pos) < k:
                continue
            end, penalty = pos[-1], 0.05
        block = "\n".join(nl[i] for i in range(s, end + 1) if nl[i])
        spans.append((s, end, difflib.SequenceMatcher(None, target, block).ratio() - penalty))
    spans.sort(key=lambda t: -t[2])
    return spans


def line_of(text, pos):
    return text.count("\n", 0, pos)


def nearest(cands, hint, line_fn):
    return min(cands, key=lambda c: abs(line_fn(c) + 1 - hint))


def compiles(src, name):
    try:
        compile(src, name, "exec")
        return True, None
    except SyntaxError as err:
        return False, err


ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "'": "'", "\\": "\\"}


def unescape(s):
    """Undo one layer of backslash escapes, for text sent as \\n and \\" instead of real characters."""
    return re.sub(r"\\(.)", lambda m: ESCAPES.get(m.group(1), m.group(0)), s, flags=re.S)


def plan_edit(text, old, new, hint=None, name="file.py"):
    """Work out the edit, retrying with escapes undone if the text as sent matches nowhere."""
    result = plan_edit_once(text, old, new, hint, name)
    if result[0] == "none" and "\\" in old:
        u_old, u_new = unescape(old), unescape(new)
        if u_old != old:
            retry = plan_edit_once(text, u_old, u_new, hint, name)
            if retry[0] != "none":
                return retry
    return result


def plan_edit_once(text, old, new, hint=None, name="file.py"):
    """Work out the edit on text (newlines normalised to LF).

    Returns (status, new_text, info); status is ok-exact, ok-flexible, ok-regex, ok-lines,
    ok-tolerant, many, none, empty or syntax.
    """
    if not old.strip():
        return "empty", None, {}
    lines = text.splitlines()
    trailing = text.endswith("\n")
    old_lines = old.splitlines()
    new_lines = new.splitlines()

    def join(result):
        return "\n".join(result) + ("\n" if trailing else "")

    out = None
    if old in text:
        pos = [m.start() for m in re.finditer(re.escape(old), text)]
        if len(pos) > 1 and hint is None:
            return "many", None, {"lines": [line_of(text, p) + 1 for p in pos]}
        p = pos[0] if len(pos) == 1 else nearest(pos, hint, lambda q: line_of(text, q))
        out = text[:p] + new + text[p + len(old):]
        s = line_of(text, p)
        status, info = "ok-exact", {"s": s, "e": s + old.count("\n"), "end_new": s + new.count("\n")}
    if out is None:
        for key in (str.rstrip, str.strip):
            hits = windows(lines, old_lines, key)
            if hits:
                if len(hits) > 1 and hint is None:
                    return "many", None, {"lines": [h + 1 for h in hits]}
                s = hits[0] if len(hits) == 1 else nearest(hits, hint, lambda h: h)
                e = s + len(old_lines) - 1
                placed = place_block(lines, s, e, old_lines, new_lines)
                out = join(lines[:s] + placed + lines[e + 1:])
                status, info = "ok-flexible", {"s": s, "e": e, "end_new": s + len(placed) - 1}
                break
    if out is None:
        ms = regex_spans(text, old)
        if ms:
            if len(ms) > 1 and hint is None:
                return "many", None, {"lines": [line_of(text, m.start()) + 1 for m in ms]}
            m = ms[0] if len(ms) == 1 else nearest(ms, hint, lambda q: line_of(text, q.start()))
            placed = apply_indentation(new_lines, m.group(1) or "")
            out = text[:m.start()] + "\n".join(placed) + text[m.end():]
            s = line_of(text, m.start())
            status, info = "ok-regex", {"s": s, "e": line_of(text, m.end()), "end_new": s + len(placed) - 1}
    if out is None:
        spans = nonblank_spans(lines, old_lines)
        label = "ok-lines"
        if not spans:
            tol = tolerant_spans(lines, old_lines)
            label = "ok-tolerant"
            if hint is not None and tol:
                spans = [nearest(tol, hint, lambda t: t[0])[:2]]
            elif tol and tol[0][2] >= 0.75 and (len(tol) == 1 or tol[1][2] <= tol[0][2] - 0.1):
                spans = [tol[0][:2]]
            elif tol and tol[0][2] >= 0.75:
                return "many", None, {"lines": [t[0] + 1 for t in tol]}
        if not spans:
            first = next(x for x in old_lines if x.strip())
            return "none", None, {"near": closest(lines, first)}
        if len(spans) > 1 and hint is None:
            return "many", None, {"lines": [sp[0] + 1 for sp in spans]}
        s, e = spans[0] if len(spans) == 1 else nearest(spans, hint, lambda t: t[0])
        placed = place_block(lines, s, e, old_lines, new_lines)
        out = join(lines[:s] + placed + lines[e + 1:])
        status, info = label, {"s": s, "e": e, "end_new": s + len(placed) - 1}
    if name.endswith(".py"):
        before, _ = compiles(text, name)
        after, err = compiles(out, name)
        if before and not after:
            info["err"] = err
            return "syntax", None, info
    return status, out, info


def numbered(lines, s, e):
    return "\n".join("%d: %s" % (i + 1, lines[i]) for i in range(max(0, s), min(len(lines), e + 1)))


def closest(lines, first_line, n=3):
    want = norm(first_line)
    scored = [(difflib.SequenceMatcher(None, want, norm(x)).ratio(), i) for i, x in enumerate(lines) if norm(x)]
    scored.sort(reverse=True)
    return [i for _, i in scored[:n]]


def workspace_root():
    """The repo directory. In the subprocess sandbox /workspace is only rewritten inside shell
    commands, so a script must find the real directory: PYTHONPATH and PWD point at it there."""
    cands = []
    for v in (os.environ.get("PYTHONPATH", "").split(os.pathsep)[0], os.environ.get("PWD", ""), WORKSPACE):
        if v and os.path.isdir(v) and v not in cands:
            cands.append(v)
    for c in cands:
        if os.path.isdir(os.path.join(c, ".git")):
            return os.path.abspath(c)
    return os.path.abspath(cands[0]) if cands else WORKSPACE


def main(argv):
    a = parse_args(argv)
    path, old, new = a.get("path"), a.get("old"), a.get("new")
    if not path or old is None or new is None:
        missing = ", ".join(k for k in ("path", "old", "new") if not a.get(k) and a.get(k) != "")
        return ("ERROR: %s missing. A value was probably cut off by a missing closing string delimiter: "
                "send path, old and new again, each value closed." % (missing or "an argument"))
    root = workspace_root()
    rel = path[len(WORKSPACE) + 1:] if path.startswith(WORKSPACE + "/") else path
    if os.path.isabs(rel) and rel.startswith(root + os.sep):
        rel = os.path.relpath(rel, root)
    rel = rel.lstrip("/")
    full = os.path.normpath(os.path.join(root, rel))
    if not full.startswith(root + os.sep):
        return "ERROR: path must be inside the repository."
    if not os.path.isfile(full):
        return "ERROR: %s does not exist. Use write_file to create a new file." % rel
    hint = None
    if a.get("line"):
        try:
            hint = int(str(a["line"]).strip())
        except ValueError:
            hint = None
    with open(full, encoding="utf-8", newline="") as f:
        raw = f.read()
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    lines = text.splitlines()
    status, out, info = plan_edit(text, old.replace("\r\n", "\n"), new.replace("\r\n", "\n"), hint, full)
    if status == "empty":
        return "ERROR: old is empty. Copy the lines to replace from read_file."
    if status == "many":
        where = ", ".join(str(x) for x in info["lines"][:6])
        return ("ERROR: old matches %d places in %s (lines %s). Add one more distinctive line to old, "
                "or pass line with the line number of the right one." % (len(info["lines"]), rel, where))
    if status == "none":
        view = "\n".join(numbered(lines, i - 1, i + 1) for i in info["near"])
        return ("ERROR: old not found in %s. The lines most like its first line are:\n%s\n"
                "read_file around the right one, then copy its first and last lines exactly." % (rel, view))
    if status == "syntax":
        err = info["err"]
        return ("ERROR: this edit would break the Python syntax of %s (%s at line %s), so the file was "
                "not changed. Check indentation and brackets in new. Current lines:\n%s"
                % (rel, err.msg, err.lineno, numbered(lines, info["s"] - 2, info["e"] + 2)))
    with open(full, "w", encoding="utf-8", newline="") as f:
        f.write(out.replace("\n", "\r\n") if crlf else out)
    result = out.splitlines()
    note = " (matched on its first and last lines)" if status == "ok-tolerant" else ""
    return "OK: replaced lines %d-%d of %s%s. Now:\n%s" % (
        info["s"] + 1, info["e"] + 1, rel, note,
        numbered(result, info["s"] - 2, max(info["s"], info["end_new"]) + 2))


if __name__ == "__main__":
    print(main(sys.argv[1:]))
