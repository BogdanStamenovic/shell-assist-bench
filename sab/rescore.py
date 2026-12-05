"""Re-score finished runs with the current scorer (final commands and every judged draft), in place.
Also reports determinism: each final is scored twice on independent fixture builds."""
import json
import sys

from .score import Scorer

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    variant = rows[0].get("variant", 0)
    tasks = {t["id"]: t for f in ("data/tasks.jsonl", "data/tasks_variant.jsonl") for t in map(json.loads, open(f))}
    S1, S2 = Scorer(variant=variant), Scorer(variant=variant)
    flips, changed = [], 0
    for i, r in enumerate(rows):
        if i and i % 60 == 0:
            for S in (S1, S2):
                S.fx.rebuild(); S._ref.clear(); S._base_state = None
        t = tasks[r["id"]]
        a = S1.score(t, r["final"])
        b = S2.score(t, r["final"])
        if a["ok"] != b["ok"]:
            flips.append((r["id"], r["arm"], r["final"]))
        changed += a["ok"] != r.get("ok")
        r.update(ok=a["ok"], reason=a["reason"], stdout=a.get("stdout", ""), stderr=a.get("stderr", ""), rc=a.get("rc"))
        for st in r["trace"]:
            if "verdict" in st:
                st["draft_ok"] = S1.score(t, st["draft"])["ok"]
                if st.get("fix"):
                    st["fix_ok"] = S1.score(t, st["fix"])["ok"]
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(path, "rows", len(rows), "ok changed vs original scoring:", changed, "nondeterministic:", flips)
    S1.fx.cleanup(); S2.fx.cleanup()
