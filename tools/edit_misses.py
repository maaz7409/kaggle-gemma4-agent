"""Why do E4B's edit_file calls miss? For each failed edit (not found), compare old_string with the text the
model last saw of that file (read_file contents, decoded), and classify the miss.

Usage: .venv/Scripts/python tools/edit_misses.py RESULTS_DIR [RESULTS_DIR ...]   (e.g. runs/gpu-e4b-*/results/*)
"""
import collections
import glob
import json
import re
import sys


def obs_content(step):
    c = (step.get("observation") or {}).get("content", "")
    if isinstance(c, str):
        try:
            c = json.loads(c)
        except Exception:
            return None
    return c if isinstance(c, dict) else None


def norm_ws(s):
    return "\n".join(" ".join(l.split()) for l in s.splitlines())


def classify(old, seen):
    """seen: list of text chunks the model saw for that file (latest last)."""
    if not seen:
        return "file never read"
    text = "\n".join(seen)
    if old in text:
        return "exact in an earlier read (file changed since)"
    # JSON-escape confusion: the model wrote the escaped form it was shown
    if "\\" in old:
        try:
            un = json.loads('"' + old.replace('"', '\\"').replace('\\\\"', '\\"') + '"')
        except Exception:
            un = None
        cand = [old.replace('\\"', '"'), old.replace("\\n", "\n").replace('\\"', '"'), old.replace("\\\\", "\\")]
        if un:
            cand.append(un)
        if any(c and c != old and c in text for c in cand):
            return "escaped form (\\\" or \\n written literally)"
    if old.strip() and old.strip() in text:
        return "leading/trailing whitespace only"
    if norm_ws(old) and norm_ws(old) in norm_ws(text):
        return "indentation/inner whitespace"
    lines = [l.strip() for l in old.splitlines() if l.strip()]
    seen_lines = {l.strip() for l in text.splitlines()}
    have = sum(l in seen_lines for l in lines)
    if lines and have == len(lines):
        return "all lines seen, not contiguous (skipped/reordered lines)"
    if have:
        return "some lines invented or altered"
    # a single line altered slightly?
    return "no line matches what was read"


def main():
    c = collections.Counter()
    examples = collections.defaultdict(list)
    for root in sys.argv[1:]:
        for tf in glob.glob(root + "/**/trace_*.json", recursive=True):
            tr = json.load(open(tf, encoding="utf-8"))
            seen = collections.defaultdict(list)
            for st in tr.get("steps", []):
                for call in st.get("tool_calls") or []:
                    name = call.get("function_name") or call.get("name")
                    a = call.get("arguments")
                    if not isinstance(a, dict):
                        continue
                    o = obs_content(st)
                    if name == "read_file" and o and o.get("status") == "ok":
                        seen[a.get("filepath")].append(o.get("content", ""))
                    elif name == "edit_file" and o:
                        msg = json.dumps(o).lower()
                        if o.get("status") == "ok":
                            continue
                        if "not found" not in msg:
                            continue
                        old = a.get("old_string")
                        if not isinstance(old, str):
                            continue
                        k = classify(old, seen.get(a.get("filepath"), []))
                        c[k] += 1
                        if len(examples[k]) < 3:
                            examples[k].append((tf.rsplit("trace_", 1)[-1], old[:160]))
    tot = sum(c.values())
    print("not-found edits:", tot)
    for k, v in c.most_common():
        print(f"  {v:4d} {v / tot:5.0%}  {k}")
    for k, ex in examples.items():
        print("==", k)
        for t, o in ex:
            print("   ", t, repr(o))


main()
