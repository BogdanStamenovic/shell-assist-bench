"""Build planner SFT rows (plus retry-format rows) from data/train_planner.jsonl."""
import json
import random
import sys

from . import flagcheck as F
from .prompts import planner_prompt
from .validate_flagcheck import mutants

rng = random.Random(7)
src = sys.argv[2] if len(sys.argv) > 2 else "data/train_planner.jsonl"
rows = [json.loads(l) for l in open(src)]
out = []
retry = 0
for r in rows:
    out.append(dict(prompt=planner_prompt(r["request"]), completion=r["command"]))
    if rng.random() < 0.15:
        bad = [m for m in mutants(r["command"], rng) if m[0] != "real"]
        if bad:
            cmd = rng.choice(bad)[2]
            rep = F.check(cmd)
            if not rep.ok:
                out.append(dict(prompt=planner_prompt(r["request"], cmd, rep.issues[0].msg), completion=r["command"]))
                retry += 1
rng.shuffle(out)
with open(sys.argv[1], "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")
print(len(rows), "pairs,", retry, "retry rows,", len(out), "total")
