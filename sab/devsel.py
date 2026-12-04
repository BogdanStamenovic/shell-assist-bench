"""Base selection on the SEED/dev split only: A0 (untuned) and A (tuned planner) per base, HF greedy."""
import json
import sys

from .hfgen import HF
from .prompts import clean_command, planner_prompt
from .score import Scorer

tasks = [json.loads(l) for l in open("data/tasks.jsonl") if json.loads(l)["split"] == "seed"]
S = Scorer()
res = {}
for name in sys.argv[1:]:
    hf = HF(f"heavy/base-{name}", {"planner": f"heavy/ckpt/planner-{name}"})
    prompts = [planner_prompt(t["request"]) for t in tasks]
    for arm, ad in (("A0", None), ("A", "planner")):
        outs = hf.generate(prompts, adapter=ad)
        ok = [S.score(t, clean_command(o))["ok"] for t, o in zip(tasks, outs)]
        res[f"{name}/{arm}"] = dict(ok=sum(ok), n=len(ok), rows=[dict(id=t["id"], out=o, ok=k) for t, o, k in zip(tasks, outs, ok)])
        print(name, arm, sum(ok), "/", len(ok), flush=True)
    del hf
json.dump(res, open("results/devsel.json", "w"), indent=1)
S.fx.cleanup()
