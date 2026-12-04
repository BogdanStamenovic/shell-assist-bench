"""Precision/recall of the flag checker on injected flags, with ground truth from execution.

For each reference command we insert one option right after the tool (after the
subcommand for git, after the operation for pacman):
  invented-long   a plausible-looking but made-up long option (munged real option names
                  plus a pool of commonly hallucinated ones)
  invented-short  a short letter the tool's docs do not list
  real            a documented option of that tool (negative control)
Ground truth: run the mutant in the sandbox; it is an invalid-flag case iff the tool
exits non-zero with an option error on stderr. Mutants whose ground truth is unclear
(no option error, but the inserted thing was supposed to be invented) are kept and
labelled by execution all the same: if the tool accepts it, it is not invented.
"""
from __future__ import annotations

import json
import random
import re
import sys

import bashlex

from . import flagcheck as F
from .flagcheck import FIND_GLOBAL
from . import sandbox

NOT_OPT_ERR = re.compile(r"may not be used together", re.I)
OPT_ERR = re.compile(r"(unrecogni[sz]ed|invalid|unknown|illegal|bad) (option|predicate|primary|argument)|^usage:|"
                     r"unknown switch|is not a git command|option .* (is )?not (recognized|supported)|"
                     r"only one operation may be used|unrecognized arguments|invalid operation|Unknown command verb|no operation specified|"
                     r"error: unknown option|did you mean", re.I | re.M)
HALLU = ["--human-readable", "--recursive", "--verbose", "--sort", "--limit", "--count-only", "--ignore-case",
         "--exclude-dir", "--all", "--quiet", "--follow", "--color", "--dry-run", "--force", "--files-only",
         "--max-results", "--older-than", "--size-only", "--show-size", "--pretty", "--since", "--include-hidden",
         "--in-place", "--no-header", "--reverse", "--numeric", "--extract", "--gzip", "--compress", "--ext"]


def munge(name: str, rng: random.Random) -> str:
    base = name[2:]
    ops = [lambda b: b.replace("-", ""), lambda b: b + "s", lambda b: b + "-all", lambda b: b + "-only",
           lambda b: "no" + b, lambda b: b[:-1] if len(b) > 4 else b + "x", lambda b: b.replace("-", "_"),
           lambda b: "show-" + b]
    return "--" + rng.choice(ops)(base)


def insertion_point(cmd: str):
    """(position, inventory key, valid option names) for the first checkable command."""
    try:
        trees = bashlex.parse(cmd)
    except Exception:
        return None
    found = []

    class V(bashlex.ast.nodevisitor):
        def visitcommand(self, n, parts):
            words = [p for p in parts if p.kind == "word"]
            if words and not found:
                found.append(words)

    for t in trees:
        V().visit(t)
    if not found:
        return None
    words = found[0]
    tool = words[0].word
    inv = F.inventory(tool)
    if inv is None or not inv.opts:
        return None
    key, valid, k = tool, set(inv.opts), 0
    if tool == "git":
        while k + 1 < len(words) and words[k + 1].word.startswith("-"):
            k += 2 if words[k + 1].word in ("-C", "-c") else 1
        if k + 1 >= len(words):
            return None
        k += 1
        key = f"git-{words[k].word}"
        sinv = F.inventory(key)
        if not sinv or not sinv.opts:
            return None
        valid = set(sinv.opts)
    elif tool == "pacman":
        k = 1
        op = words[1].word[1] if len(words) > 1 else ""
        valid = inv.sections.get(op, set())
    elif tool == "tar" and len(words) > 1 and not words[1].word.startswith("-"):
        k = 1
    elif tool == "find":
        while k + 1 < len(words) and not words[k + 1].word.startswith("-"):
            k += 1
    return words[k].pos[1], key, valid


def mutants(cmd: str, rng: random.Random):
    ip = insertion_point(cmd)
    if not ip:
        return []
    pos, key, valid = ip
    longs = sorted(v for v in valid if v.startswith("--"))
    shorts = sorted(v for v in valid if re.fullmatch(r"-[A-Za-z]", v))
    out = []
    # invented long: munged real one, or a commonly hallucinated one
    if longs:
        for _ in range(3):
            cand = munge(rng.choice(longs), rng)
            if cand not in valid:
                out.append(("invented-long", cand))
                break
    h = rng.choice(HALLU)
    if h not in valid:
        out.append(("invented-long", h))
    if key == "find":
        out.append(("invented-long", rng.choice(["-size-gt", "-modified", "-extension", "-filetype", "-maxsize", "-older"])))
    letters = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if f"-{c}" not in valid]
    if letters and key != "find":
        out.append(("invented-short", "-" + rng.choice(letters)))
    # real options without required arguments (negative controls)
    inv = F.inventory(key)
    noarg = [v for v in valid if not (key == "find" and (FIND_GLOBAL.fullmatch(v) or v in ("-help", "--help", "-n") or not re.fullmatch(r"-[a-z][a-z0-9_]*", v))) and inv.opts.get(v) and inv.opts[v].arg != "req" and v not in ("--help", "-h", "--version", "-V", "--usage", "-?")
             and not (key == "find" and v in ("-delete", "-quit", "-prune", "-o", "-or", "-a", "-and", "-not", "-follow"))
             and not (key.startswith("pacman") and re.fullmatch(r"-[A-Z]", v))]
    for v in rng.sample(sorted(noarg), min(2, len(noarg))):
        out.append(("real", v))
    return [(kind, flag, cmd[:pos] + " " + flag + cmd[pos:]) for kind, flag in out]


def main():
    tasks = [json.loads(l) for l in open(sys.argv[1])]
    rng = random.Random(1234)
    fx = sandbox.Fixture()
    rows = []
    for t in tasks:
        for ref in t["refs"][:1]:
            for kind, flag, m in mutants(ref, rng):
                # pipefail so a rejected option early in a pipeline still shows up in rc
                r = sandbox.run("set -o pipefail; " + m, fx, timeout=10, setup=t.get("setup", ""))
                # injected real options are negatives by construction: the tool knows them. If the
                # tool still errors (e.g. pacman -Qo -n: conflicting real flags) that is misuse,
                # which this checker is not meant to catch; recorded in `real_but_failed`.
                truth_bad = kind != "real" and (r.rc not in (0, None)) and bool(OPT_ERR.search(r.stderr)) and not NOT_OPT_ERR.search(r.stderr)
                rep = F.check(m)
                rows.append(dict(task=t["id"], kind=kind, flag=flag, cmd=m, truth_bad=truth_bad,
                                 flagged=not rep.ok, stderr=r.stderr[:200], issues=[i.msg for i in rep.issues]))
    fx.cleanup()
    F.harvester().save()
    tp = sum(r["truth_bad"] and r["flagged"] for r in rows)
    fp = sum((not r["truth_bad"]) and r["flagged"] for r in rows)
    fn = sum(r["truth_bad"] and not r["flagged"] for r in rows)
    tn = sum((not r["truth_bad"]) and not r["flagged"] for r in rows)
    summary = dict(n=len(rows), tp=tp, fp=fp, fn=fn, tn=tn,
                   real_but_failed=sum(r["kind"] == "real" and bool(OPT_ERR.search(r["stderr"])) for r in rows),
                   precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                   by_kind={k: dict(n=sum(r["kind"] == k for r in rows),
                                    truth_bad=sum(r["kind"] == k and r["truth_bad"] for r in rows),
                                    flagged=sum(r["kind"] == k and r["flagged"] for r in rows))
                            for k in ("invented-long", "invented-short", "real")})
    json.dump(dict(summary=summary, rows=rows), open(sys.argv[2], "w"), indent=1)
    print(json.dumps(summary, indent=1))
    for r in rows:
        if r["truth_bad"] != r["flagged"]:
            print("MISS" if r["truth_bad"] else "FALSE", r["kind"], repr(r["cmd"]), "|", r["stderr"][:120].replace("\n", " "), "|", r["issues"])


if __name__ == "__main__":
    main()
