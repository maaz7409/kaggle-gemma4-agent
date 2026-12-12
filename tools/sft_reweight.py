"""Data v4 from data v3 records: no forced key order, fewer duplicate contexts, recovery weighted x2.

- Every target loses its {"order": ...} option, so edit calls are trained in the order the chat template
  renders them (the model's own habit), not old_string first (v2 made old_strings short: "matched several").
- Edit records of one run that are prefixes of each other are merged into the longest one, so their edits
  share one sequence instead of re-rendering the same ~10k-token context per edit. Edit records of a solved
  run whose trajectory record already holds that message as a solved_step are dropped (already trained).
- Recovery records (synthetic and natural re-reads after a failed edit) are written twice.
Usage: .venv/Scripts/python tools/sft_reweight.py IN.jsonl OUT.jsonl   (data v4: runs/sft/e4b-v3.jsonl -> e4b-v4.jsonl)
"""
import collections
import hashlib
import json
import sys


def key(r):
    m = r["meta"]
    return (m["task"], m["source"], m.get("arm", ""))


def main():
    src, out = sys.argv[1], sys.argv[2]
    rs = [json.loads(line) for line in open(src, encoding="utf-8")]
    for r in rs:
        r["targets"] = [t[:3] for t in r["targets"]]
    groups = collections.defaultdict(list)
    for r in rs:
        groups[key(r)].append(r)
    kept, c = [], collections.Counter()
    for g in groups.values():
        trajs = [r for r in g if r["kind"] == "trajectory"]
        edits = [r for r in g if r["kind"] == "edit"]
        other = [r for r in g if r["kind"] not in ("trajectory", "edit")]
        kept += trajs
        c["trajectory"] += len(trajs)
        enc = lambda ms: [json.dumps(m, sort_keys=True) for m in ms]
        tenc = [(enc(t["messages"]), {x[0] for x in t["targets"]}) for t in trajs]
        merged = []  # [record, encoded messages]
        for r in sorted(edits, key=lambda r: -len(r["messages"])):
            e = enc(r["messages"])
            i = r["targets"][0][0]
            if any(len(te) > i and te[: i + 1] == e[: i + 1] and i in tix for te, tix in tenc):
                c["edit_dropped_in_trajectory"] += 1
                continue
            for m in merged:
                if len(m[1]) >= len(e) and m[1][: len(e)] == e:
                    have = {x[0] for x in m[0]["targets"]}
                    m[0]["targets"] += [t for t in r["targets"] if t[0] not in have]
                    c["edit_merged"] += 1
                    break
            else:
                merged.append([r, e])
        for m, _ in merged:
            m["targets"].sort()
            kept.append(m)
        c["edit_records"] += len(merged)
        for r in other:
            kept.append(r)
            c[r["kind"]] += 1
            if r["kind"] == "recovery":
                dup = json.loads(json.dumps(r))
                dup["id"] = hashlib.sha1((r["id"] + "-dup").encode()).hexdigest()[:12]
                kept.append(dup)
                c["recovery_dup"] += 1
    with open(out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tk = collections.Counter(t[1] for r in kept for t in r["targets"])
    print(len(rs), "->", len(kept), "records", dict(c))
    print("targets", dict(tk))


main()
