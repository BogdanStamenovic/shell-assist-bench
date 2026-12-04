import json, sys
from sab.score import Scorer, same_output
tasks = [json.loads(l) for l in open(sys.argv[1])]
S = Scorer(variant=int(sys.argv[2]) if len(sys.argv) > 2 else 0); base = S.base_state(); bad = 0
for t in tasks:
    probs = []
    if t["mode"] != "equiv":
        rs = S.refs(t)
        for r, rr in zip(t["refs"], rs):
            if rr.timed_out or rr.rc not in (0,): probs.append(f"rc={rr.rc} {r!r}: {rr.stderr[:150]}")
            if t["mode"] == "state" and rr.state == base: probs.append(f"no state change: {r!r}")
            if t["mode"] != "state" and not rr.stdout.strip(): probs.append(f"empty stdout: {r!r}")
        for r in t["refs"][1:]:
            if not S.score(t, r)["ok"]: probs.append(f"alt ref disagrees: {r!r}")
    for triv in ["true", "ls", "cat /dev/null"]:
        if S.score(t, triv)["ok"]: probs.append(f"trivial passes: {triv}")
    if probs:
        bad += 1; print(t["id"], *probs, sep="\n   ")
print("tasks", len(tasks), "with problems", bad)
S.fx.cleanup()
