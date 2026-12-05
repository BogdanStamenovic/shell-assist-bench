"""Planner v2 SFT rows: phase-1 pairs + phase-2 pairs, every prompt in the v2 format with a
directory listing, half of them augmented (renamed directories, distractor entries, other cwd),
plus ~15% retry-format rows as in phase 1.

usage: python -m sab.build_sft2 OUT.jsonl
"""
import json
import random
import sys

from . import ctx
from . import flagcheck as F
from .prompts import planner_prompt_v2
from .validate_flagcheck import mutants

rng = random.Random(11)
rows = [json.loads(l) for l in open("data/train_planner.jsonl")] + [json.loads(l) for l in open("data/train_planner2.jsonl")]
out, retry = [], 0
for r in rows:
    req, cmd, cwd, entries = ctx.augment(r["request"], r["command"], rng)
    out.append(dict(prompt=planner_prompt_v2(req, cwd, entries), completion=cmd))
    if rng.random() < 0.15:
        bad = [m for m in mutants(cmd, rng) if m[0] != "real"]
        if bad:
            b = rng.choice(bad)[2]
            rep = F.check(b)
            if not rep.ok:
                out.append(dict(prompt=planner_prompt_v2(req, cwd, entries, b, rep.issues[0].msg), completion=cmd))
                retry += 1
rng.shuffle(out)
with open(sys.argv[1], "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")
print(len(rows), "pairs,", retry, "retry rows,", len(out), "total")
