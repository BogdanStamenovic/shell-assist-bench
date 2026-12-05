"""Filter phase-2 pairs: execute all three independent answers, keep the request when at least two
agree (same result), with a command from the majority. Then flag check, dedup (also against phase-1
data), and leakage against EVERY held-out set (test, variant, unnamed): command equal to a reference,
or request cosine >= 0.90 by bge-m3.

usage: python -m sab.filter2 data/tasks.jsonl data/tasks_variant.jsonl data/tasks_unnamed.jsonl
writes data/train_planner2.jsonl and data/filter2_report.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from . import flagcheck as F
from . import sandbox
from .datagen2 import GEN2
from .filter import LEAK_COS, canon, embed, same_result
from .score import norm_cmd


def main():
    held = []
    for p in sys.argv[1:]:
        held += [t for t in map(json.loads, open(p)) if t["split"] != "seed"]
    pairs = []
    for f in sorted(GEN2.glob("*.json")):
        pairs.extend(json.loads(f.read_text())["pairs"])
    stats = Counter(raw=len(pairs))
    seen = {canon(json.loads(l)["command"]) for l in open("data/train_planner.jsonl")}
    fx = sandbox.Fixture()
    base = sandbox.run("true", fx).state
    kept = []
    for i, p in enumerate(pairs):
        if i and i % 150 == 0:
            print(i, dict(stats), flush=True)
            fx.rebuild()
            base = sandbox.run("true", fx).state
        cands = [c.strip() for c in (p.get("command"), p.get("command2"), p.get("command3")) if isinstance(c, str) and c.strip()]
        if len(cands) < 2:
            stats["too_few_answers"] += 1
            continue
        if canon(cands[0]) in seen:
            stats["dup"] += 1
            continue
        if p["tool"] == "systemctl":
            norms = Counter(norm_cmd(c) for c in cands)
            top, n = norms.most_common(1)[0]
            if n < 2:
                stats["no_majority"] += 1
                continue
            cmd = next(c for c in cands if norm_cmd(c) == top)
            agree = n
        else:
            res = [sandbox.run(c, fx) for c in cands]
            good = [k for k, r in enumerate(res)
                    if not r.timed_out and r.rc == 0 and not (r.state == base and not r.stdout.strip())]
            if not good:
                stats["exec_fail_or_empty"] += 1
                continue
            best, agree = None, 0
            for k in good:
                n = sum(1 for j in good if same_result(res[k], res[j], base))
                if n > agree:
                    best, agree = k, n
            if agree < 2:
                stats["no_majority"] += 1
                continue
            cmd = cands[best]
        if not F.check(cmd).ok:
            stats["flagcheck_reject"] += 1
            continue
        if canon(cmd) in seen:
            stats["dup"] += 1
            continue
        seen.add(canon(cmd))
        stats[f"agree_{agree}_of_{len(cands)}"] += 1
        kept.append(dict(request=p["request"], command=cmd, tool=p["tool"], kind=p["kind"], agree=agree,
                         first_agreed=bool(cands and cmd == cands[0])))
    fx.cleanup()
    stats["after_exec_and_majority"] = len(kept)
    held_cmds = {norm_cmd(r) for t in held for r in t["refs"]} | {canon(r) for t in held for r in t["refs"]}
    ev = embed([p["request"] for p in kept])
    eh = embed([t["request"] for t in held])
    sims = ev @ eh.T
    final, leaked = [], []
    for p, srow in zip(kept, sims):
        j = int(srow.argmax())
        if canon(p["command"]) in held_cmds or norm_cmd(p["command"]) in held_cmds:
            leaked.append(dict(p, reason="command==held-out ref", held=held[j]["id"]))
        elif srow[j] >= LEAK_COS:
            leaked.append(dict(p, reason=f"cos={srow[j]:.3f}", held=held[j]["id"], held_request=held[j]["request"]))
        else:
            final.append(dict(p, max_held_cos=float(srow[j])))
    stats["leak_dropped"] = len(leaked)
    stats["final"] = len(final)
    stats.update({f"final_{k}": v for k, v in Counter(f"{p['kind']}:{p['tool']}" for p in final).items()})
    with open("data/train_planner2.jsonl", "w") as f:
        for p in final:
            f.write(json.dumps(p) + "\n")
    json.dump(dict(stats=stats, leaked=leaked), open("data/filter2_report.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
