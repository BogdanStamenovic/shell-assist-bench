"""Build checker-model SFT data.

Rows: prompt = checker_prompt(request, draft, man excerpts of the draft's options),
completion = "OK" or "FIX: <reference command>".
Drafts come from
  1. cross-fit planners: a planner trained on fold k drafts commands for fold 1-k
     (2 sampled drafts per request at T=0.7 plus the greedy one), and
  2. synthetic semantic mutations of the reference command.
Every draft is labelled by EXECUTION against the reference command (systemctl: by
normalised equivalence). Drafts that fail the flag checker are dropped: in arm C the
checker model only ever sees drafts that already passed it.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter

from . import flagcheck as F
from . import sandbox
from .filter import same_result
from .hfgen import HF
from .prompts import checker_prompt, clean_command, planner_prompt
from .score import norm_cmd

rng = random.Random(11)


def mutations(cmd: str) -> list[tuple[str, str]]:
    out = []
    for m in re.finditer(r"(?<=\s)([+-])(\d+)(?=[kMGcd]?\b)", cmd):  # -mtime +7 <-> -7
        flip = "-" if m.group(1) == "+" else "+"
        out.append(("sign-flip", cmd[:m.start(1)] + flip + cmd[m.end(1):]))
    for m in re.finditer(r"(?<=\s)(\d+)(?=\b)", cmd):  # head -n 5 -> 6 / numbers off by one or scaled
        n = int(m.group(1))
        if 0 < n < 10000:
            out.append(("number", cmd[:m.start()] + str(n * 2 if n > 2 else n + 1) + cmd[m.end():]))
    toks = cmd.split(" ")
    flag_idx = [i for i, t in enumerate(toks) if re.fullmatch(r"-[A-Za-z]{1,3}|--[a-z][\w-]+", t)]
    for i in flag_idx:  # drop a flag
        out.append(("drop-flag", " ".join(toks[:i] + toks[i + 1:])))
    swaps = [("head", "tail"), ("tail", "head"), ("-rn", "-n"), ("sort -r", "sort"), ("-l ", "-c "), ("-c ", "-l "),
             ("-type f", "-type d"), ("-type d", "-type f"), ("-name", "-iname"), ("-iname", "-name"), ("czf", "cjf"),
             ("xzf", "tzf"), (" -i ", " "), ("-delete", "-print"), ("uniq -c", "uniq"), ("sort -u", "sort"),
             ("-maxdepth 1 ", ""), ("/ ", " "), ("-p err", "-p warning"), ("-b -1", "-b"), ("-r ", "-R "),
             ("-Qe", "-Q"), ("-Qdt", "-Qd"), ("--oneline", "--stat"), ("-nr", "-r"), ("-k2", "-k1"), ("-f2", "-f1")]
    for a, b in swaps:
        if a in cmd:
            out.append(("swap", cmd.replace(a, b, 1)))
    rng.shuffle(out)
    return out[:3]


def label(fx, base, req_cmd, draft, tool) -> bool | None:
    """True = draft equivalent to reference."""
    if tool == "systemctl":
        return norm_cmd(draft) == norm_cmd(req_cmd)
    r1 = sandbox.run(req_cmd, fx)
    r2 = sandbox.run(draft, fx)
    if r1.timed_out or r1.rc != 0:
        return None
    if r2.timed_out:
        return False
    return same_result(r1, r2, base)


def main():
    folds = [[json.loads(l) for l in open(f"heavy/data/fold{k}.jsonl")] for k in (0, 1)]
    cands = []  # (pair, draft, source)
    for k in (0, 1):
        hf = HF("heavy/base-coder", {"p": f"heavy/ckpt/planner-coder-fold{k}"})
        other = folds[1 - k]
        prompts = [planner_prompt(p["request"]) for p in other]
        greedy = hf.generate(prompts, adapter="p")
        s1 = hf.generate(prompts, adapter="p", temperature=0.7)
        s2 = hf.generate(prompts, adapter="p", temperature=0.7)
        for p, *ds in zip(other, greedy, s1, s2):
            for d in dict.fromkeys(clean_command(x) for x in ds):
                if d:
                    cands.append((p, d, "crossfit"))
        del hf
    for fold in folds:
        for p in fold:
            for kind, m in mutations(p["command"]):
                if m != p["command"]:
                    cands.append((p, m, "mut:" + kind))
    fx = sandbox.Fixture()
    base = sandbox.run("true", fx).state
    rows, stats = [], Counter()
    for i, (p, d, src) in enumerate(cands):
        if i and i % 500 == 0:
            fx.rebuild()
            base = sandbox.run("true", fx).state
            print(i, len(cands), dict(stats), flush=True)
        if not F.check(d).ok:
            stats["flag_reject"] += 1
            continue
        ok = label(fx, base, p["command"], d, p["tool"])
        if ok is None:
            stats["ref_failed"] += 1
            continue
        stats[f"{src.split(':')[0]}:{'ok' if ok else 'bad'}"] += 1
        rows.append(dict(request=p["request"], draft=d, ok=ok, fix=p["command"], src=src, tool=p["tool"]))
    fx.cleanup()
    # add the references themselves as approvals, then balance to ~50/50
    seen = {(r["request"], r["draft"]) for r in rows}
    for fold in folds:
        for p in fold:
            if (p["request"], p["command"]) not in seen:
                rows.append(dict(request=p["request"], draft=p["command"], ok=True, fix=p["command"], src="ref", tool=p["tool"]))
    good = [r for r in rows if r["ok"]]
    bad = [r for r in rows if not r["ok"]]
    rng.shuffle(good)
    good = good[: int(len(bad) * 1.2)]
    final = good + bad
    rng.shuffle(final)
    with open("data/train_checker.jsonl", "w") as f, open("heavy/data/sft_checker.jsonl", "w") as g:
        for r in final:
            f.write(json.dumps(r) + "\n")
            docs = F.excerpts(r["draft"])
            g.write(json.dumps(dict(prompt=checker_prompt(r["request"], r["draft"], docs),
                                    completion="OK" if r["ok"] else f"FIX: {r['fix']}")) + "\n")
    stats.update(final_ok=len(good), final_bad=len(bad))
    stats.update({f"bad_src_{k}": v for k, v in Counter(r["src"].split(":")[0] for r in bad).items()})
    json.dump(dict(stats), open("data/checker_data_report.json", "w"), indent=1)
    print(json.dumps(dict(stats), indent=1))


if __name__ == "__main__":
    main()
