"""Filter generated pairs: execution, self-consistency, flag check, dedup, test-set leakage.

Writes data/train_planner.jsonl and data/filter_report.json with counts per stage.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from . import flagcheck as F
from . import sandbox
from .score import norm_cmd, norm_lines, numbers

HEAVY = Path(os.environ.get("SAB_HEAVY", "/mnt/offload/shell-assist-bench"))
GEN = HEAVY / "data" / "gen"
OLLAMA = "http://" + os.environ.get("OLLAMA_HOST", "127.0.0.1:11435")
LEAK_COS = 0.90


def embed(texts: list[str]) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 64):
        body = json.dumps({"model": "bge-m3", "input": texts[i:i + 64]}).encode()
        req = urllib.request.Request(OLLAMA + "/api/embed", body, {"Content-Type": "application/json"})
        out.extend(json.loads(urllib.request.urlopen(req, timeout=300).read())["embeddings"])
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def canon(cmd: str) -> str:
    return re.sub(r"\s+", " ", cmd.strip()).replace('"', "'")


def same_result(a: sandbox.Result, b: sandbox.Result, base_state: str) -> bool:
    if a.state != base_state or b.state != base_state:
        return a.state == b.state
    if Counter(norm_lines(a.stdout)) == Counter(norm_lines(b.stdout)):
        return True
    na, nb = numbers(a.stdout), numbers(b.stdout)
    return 0 < len(na) <= 3 and na == nb and len(a.stdout.splitlines()) <= 3


def main():
    tasks = [json.loads(l) for l in open(sys.argv[1])]
    test = [t for t in tasks if t["split"] == "test"]
    pairs = []
    for f in sorted(GEN.glob("*-*.json")):
        pairs.extend(json.loads(f.read_text())["pairs"])
    stats = Counter(raw=len(pairs))
    fx = sandbox.Fixture()
    base = sandbox.run("true", fx).state
    kept, seen = [], set()
    for i, p in enumerate(pairs):
        if i and i % 200 == 0:
            print(i, dict(stats), flush=True)
            fx.rebuild()  # keep mtime-relative tasks honest over a long run
            base = sandbox.run("true", fx).state
        c1, c2 = p["command"].strip(), (p.get("command2") or "").strip()
        key = canon(c1)
        if key in seen:
            stats["dup"] += 1
            continue
        seen.add(key)
        if not F.check(c1).ok:
            stats["flagcheck_reject"] += 1
            continue
        if p["tool"] == "systemctl":
            # not executable here: keep only when the independent answer is equivalent
            if c2 and norm_cmd(c1) == norm_cmd(c2):
                kept.append(p)
            else:
                stats["inconsistent"] += 1
            continue
        r1 = sandbox.run(c1, fx)
        if r1.timed_out or r1.rc != 0 or (r1.state == base and not r1.stdout.strip()):
            stats["exec_fail_or_empty"] += 1
            continue
        if not c2:
            stats["no_second_answer"] += 1
            continue
        r2 = sandbox.run(c2, fx)
        if not same_result(r1, r2, base):
            stats["inconsistent"] += 1
            continue
        kept.append(p)
    fx.cleanup()
    stats["after_exec_and_consistency"] = len(kept)

    # leakage vs the held-out test set
    test_cmds = {norm_cmd(r) for t in test for r in t["refs"]}
    test_canon = {canon(r) for t in test for r in t["refs"]}
    ev = embed([p["request"] for p in kept])
    et = embed([t["request"] for t in test])
    sims = ev @ et.T
    final, leaked = [], []
    for p, srow in zip(kept, sims):
        j = int(srow.argmax())
        reason = None
        if canon(p["command"]) in test_canon or norm_cmd(p["command"]) in test_cmds:
            reason = "command==test ref"
        elif srow[j] >= LEAK_COS:
            reason = f"request cos={srow[j]:.3f}"
        if reason:
            leaked.append(dict(request=p["request"], command=p["command"], test_id=test[j]["id"],
                               test_request=test[j]["request"], reason=reason, cos=float(srow[j])))
        else:
            p["max_test_cos"] = float(srow[j])
            final.append(p)
    stats["leak_dropped"] = len(leaked)
    stats["leak_dropped_cmd_equal"] = sum(l["reason"].startswith("command") for l in leaked)
    stats["final"] = len(final)
    stats.update({f"final_{k}": v for k, v in Counter(p["tool"] for p in final).items()})
    # near-threshold examples, so the threshold can be judged by a reader
    near = sorted(((float(s.max()), p["request"], test[int(s.argmax())]["request"]) for p, s in zip(kept, sims)
                   if 0.85 <= s.max() < LEAK_COS), reverse=True)[:15]
    Path("data").mkdir(exist_ok=True)
    with open("data/train_planner.jsonl", "w") as f:
        for p in final:
            f.write(json.dumps(dict(request=p["request"], command=p["command"], tool=p["tool"])) + "\n")
    json.dump(dict(stats=stats, leak_threshold=LEAK_COS, leaked=leaked, kept_just_below_threshold=near),
              open("data/filter_report.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
