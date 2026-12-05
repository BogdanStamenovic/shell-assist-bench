"""Turn run jsonl files into the numbers for REPORT.md.

usage: python -m sab.analyze GPU_RUN.jsonl [VARIANT_RUN.jsonl] [CPU_RUN.jsonl] > results/summary.json
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict

from . import flagcheck as F

ARMS = ["A0", "A", "B", "C", "R", "Bq4", "B2"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def mcnemar_exact(b, c):
    """two-sided exact binomial test on discordant pairs b (X ok, Y fail) and c (X fail, Y ok)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return round(min(1.0, 2 * p), 4)


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (i - lo), 3)


OPT_VALUE_ERR = re.compile(r"invalid (argument|number|time|date|mode|line|count|value|regular)|requires an argument|"
                           r"missing argument|Failed to parse|not a valid|unknown (unit|type)|invalid \w+ specification|"
                           r"must be|expects|cannot be used|may not be used|unknown argument|bad (argument|value)", re.I)
SYNTAX_ERR = re.compile(r"syntax error|unexpected EOF|unterminated|unmatched|parse error|missing terminating|"
                        r"unknown command: `|unbalanced|Unmatched", re.I)
GENERIC = {"sort", "head", "tail", "wc", "uniq", "cut", "cat", "echo", "xargs", "tr", "awk", "sed", "grep"}


def main_tools(cmd):
    try:
        return set(F.check(cmd).tools)
    except Exception:
        return set()


def taxonomy(row, task):
    """Bucket a FAILED row. Buckets: invented-option, bad-option-value, wrong-tool, syntax-quoting,
    wrong-semantics, other. Rules are ordered; the first that fires wins."""
    final = row["final"]
    if not final:
        return "other"
    try:
        rep = F.check(final)
    except Exception:
        rep = None
    if rep is not None and not rep.ok:
        msgs = " ".join(i.msg for i in rep.issues)
        if "parse error" in msgs:
            return "syntax-quoting"
        return "invented-option"
    err = row.get("stderr", "") or ""
    if SYNTAX_ERR.search(err):
        return "syntax-quoting"
    ref_tools = set().union(*(main_tools(r) for r in task["refs"])) if task["mode"] != "equiv" else {
        r.split()[0] for r in task["refs"]}
    cand_tools = main_tools(final) if task["mode"] != "equiv" else {final.split()[0]} if final.split() else set()
    core_ref = ref_tools - GENERIC or ref_tools
    if not (core_ref & cand_tools):
        return "wrong-tool"
    if OPT_VALUE_ERR.search(err) or (row.get("rc") not in (0, None) and re.search(r"usage:|Try '.*--help'", err, re.I)):
        return "bad-option-value"
    if row.get("reason") == "timeout":
        return "other"
    return "wrong-semantics"


def summarize(rows, tasks):
    by = defaultdict(dict)
    for r in rows:
        by[r["arm"]][r["id"]] = r
    out = {}
    ids = sorted(set.intersection(*(set(by[a]) for a in by)))
    for a in ARMS:
        if a not in by:
            continue
        rs = [by[a][i] for i in ids]
        k = sum(r["ok"] for r in rs)
        n = len(rs)
        strict = sum(r["ok"] and r["named_tool_used"] is not False for r in rs)
        inv = sum(not r["flag_ok_final"] for r in rs)
        lat = [r["latency"] for r in rs]
        out[a] = dict(quant=rs[0].get("quant"), n=n, ok=k, rate=round(k / n, 3), ci95=wilson(k, n), ok_named_tool=strict,
                      rate_named_tool=round(strict / n, 3), invented_flag_final=inv, invented_flag_rate=round(inv / n, 3),
                      warn=sum(r["warn"] for r in rs), mean_calls=round(sum(r["calls"] for r in rs) / n, 2),
                      lat_p50=pct(lat, .5), lat_p95=pct(lat, .95),
                      per_tool={t: f"{sum(r['ok'] for r in rs if r['tool'] == t)}/{sum(r['tool'] == t for r in rs)}"
                                for t in sorted({r["tool"] for r in rs})})
        # B/C: drafts rejected by the flag checker at least once, and recovered
        if a in ("B", "C", "Bq4"):
            fl = [r for r in rs if any(not s["flag_ok"] for s in r["trace"])]
            out[a]["flag_rejected_any"] = len(fl)
            out[a]["flag_rejected_then_ok"] = sum(r["ok"] for r in fl)
    pairs = {}
    for x, y in [("B", "B2"), ("B", "Bq4"), ("A0", "A"), ("A", "B"), ("B", "C"), ("A", "C"), ("C", "R"), ("B", "R"), ("A", "R")]:
        if x in by and y in by:
            b = sum(by[x][i]["ok"] and not by[y][i]["ok"] for i in ids)
            c = sum((not by[x][i]["ok"]) and by[y][i]["ok"] for i in ids)
            pairs[f"{x}_vs_{y}"] = dict(x_only=b, y_only=c, p_mcnemar=mcnemar_exact(b, c))
    out["paired"] = pairs
    # checker model confusion on every draft it judged (arm C)
    if "C" in by:
        conf = Counter()
        fixes = Counter()
        for r in by["C"].values():
            for s in r["trace"]:
                if "verdict" not in s:
                    continue
                truth = "good" if s["draft_ok"] else "bad"
                v = "approve" if s["verdict"] in ("ok", "unparsed") else "fix"
                conf[f"{truth}_{v}"] += 1
                if v == "fix":
                    fixes[f"draft_{truth}_fix_{'ok' if s.get('fix_ok') else 'wrong'}"] += 1
        g = conf["good_approve"] + conf["good_fix"]
        bd = conf["bad_approve"] + conf["bad_fix"]
        out["checker_model"] = dict(conf, **fixes, false_reject_rate=round(conf["good_fix"] / g, 3) if g else None,
                                    false_approve_rate=round(conf["bad_approve"] / bd, 3) if bd else None,
                                    judged=g + bd)
    # failure taxonomy for A and B
    tmap = {t["id"]: t for t in tasks}
    tax = {}
    for a in ("A", "B", "C", "R", "A0"):
        if a in by:
            tax[a] = dict(Counter(taxonomy(r, tmap[r["id"]]) for r in by[a].values() if not r["ok"]))
    out["taxonomy"] = tax
    return out, by


def main():
    tasks = {}
    for f in ("data/tasks.jsonl", "data/tasks_variant.jsonl"):
        for t in map(json.loads, open(f)):
            tasks[t["id"]] = t
    res = {}
    for path in sys.argv[1:]:
        rows = [json.loads(l) for l in open(path)]
        s, _ = summarize(rows, list(tasks.values()))
        res[path] = s
    json.dump(res, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
