"""Out-of-sample flag-checker evaluation on every unique command any arm produced (finals and drafts),
ground truth by execution: the real tool rejects an option / subcommand (stderr option error, rc != 0).
systemctl drafts are excluded (no systemd in the sandbox, though option parsing happens first)."""
import json
import sys

from . import flagcheck as F
from . import sandbox
from .validate_flagcheck import NOT_OPT_ERR, OPT_ERR

cmds = {}
for path in sys.argv[1:]:
    for r in map(json.loads, open(path)):
        src = r["arm"]
        for c in [r["final"]] + [s["draft"] for s in r["trace"]] + [s.get("fix", "") for s in r["trace"]]:
            if c and r["tool"] != "systemctl":
                cmds.setdefault(c, set()).add(src)
fx = sandbox.Fixture()
rows = []
for i, c in enumerate(cmds):
    if i and i % 200 == 0:
        fx.rebuild()
    rep = F.check(c)
    r = sandbox.run("set -o pipefail; " + c, fx)
    unknown_cmd = "command not found" in r.stderr or "syntax error" in r.stderr or "unexpected EOF" in r.stderr
    truth_bad = (r.rc not in (0, None) and (bool(OPT_ERR.search(r.stderr)) or unknown_cmd)
                 and not NOT_OPT_ERR.search(r.stderr))
    rows.append(dict(cmd=c, arms=sorted(cmds[c]), flagged=not rep.ok, truth_bad=truth_bad,
                     issues=[x.msg for x in rep.issues], stderr=r.stderr[:200]))
fx.cleanup()
tp = sum(r["flagged"] and r["truth_bad"] for r in rows)
fp = sum(r["flagged"] and not r["truth_bad"] for r in rows)
fn = sum(r["truth_bad"] and not r["flagged"] for r in rows)
tn = len(rows) - tp - fp - fn
s = dict(n=len(rows), tp=tp, fp=fp, fn=fn, tn=tn, precision=round(tp / max(1, tp + fp), 3), recall=round(tp / max(1, tp + fn), 3),
         false_reject_rate_on_valid=round(fp / max(1, fp + tn), 4))
json.dump(dict(summary=s, disagreements=[r for r in rows if r["flagged"] != r["truth_bad"]]),
          open("results/flagcheck_out_of_sample.json", "w"), indent=1)
print(json.dumps(s))
for r in rows:
    if r["flagged"] != r["truth_bad"]:
        print("FP" if r["flagged"] else "FN", r["arms"], r["cmd"][:90], "|", (r["issues"] or [""])[0][:60], "|", r["stderr"][:70].replace("\n", " "))
