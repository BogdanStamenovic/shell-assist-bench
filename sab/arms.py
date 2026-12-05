"""Run the arms (A0, A, B, C, R) through Ollama and score them.

usage: python -m sab.arms TASKS.jsonl OUT.jsonl --arms A0,A,B,C,R [--variant 0] [--cpu] [--ids f01,f02]
Each output row: task id, arm, final command, ok, timings, model calls, attempts, and for B/C the
per-attempt trace (draft, flag-check result, checker verdict, whether that draft was actually correct).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import urllib.request
from collections import Counter

from . import flagcheck as F
from .prompts import CHECKER_SYS, PLANNER_SYS, chatml, checker_prompt, clean_command, parse_checker, planner_prompt, planner_prompt_v2
VARIANT = 0
from .score import Scorer

OLLAMA = "http://" + os.environ.get("OLLAMA_HOST", "127.0.0.1:11435")
MODELS = dict(base="sab-coder-base", planner="sab-planner", planner2=os.environ.get("SAB_PLANNER2", "sab-planner2"), checker="sab-checker", ref="qwen3:4b-instruct-2507-q8_0", planner_q4="sab-planner-q4")
QUANT = dict(A0="q8_0", A="q8_0", B="q8_0", C="q8_0", R="q8_0", Bq4="q4_K_M", B2="q8_0", Av2="q8_0", Bv2="q8_0")
MAX_ATTEMPTS = 3
TOOL_WORDS = ["find", "tar", "grep", "zgrep", "sed", "du", "sort", "xargs", "rsync", "git", "journalctl", "systemctl",
              "pacman", "awk", "cut", "wc", "head", "tail", "uniq", "gzip"]


class Ollama:
    def __init__(self, cpu: bool = False):
        self.opts = dict(temperature=0, num_predict=160, seed=0)
        if cpu:
            self.opts.update(num_gpu=0, num_thread=4)
        self.calls = 0

    def gen(self, model: str, prompt: str, temperature: float | None = None) -> tuple[str, dict]:
        opts = dict(self.opts, stop=["<|im_end|>", "<|endoftext|>"])
        if temperature is not None:
            opts["temperature"] = temperature
        body = dict(model=model, prompt=prompt, raw=True, stream=False, keep_alive="30m", options=opts)
        t0 = time.perf_counter()
        r = json.loads(urllib.request.urlopen(urllib.request.Request(
            OLLAMA + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900).read())
        self.calls += 1
        return r["response"], dict(wall=time.perf_counter() - t0, load=r.get("load_duration", 0) / 1e9,
                                   prompt_tokens=r.get("prompt_eval_count", 0), gen_tokens=r.get("eval_count", 0))


# ------------------------------------------------------------------ BM25 retrieval for arm R
class BM25:
    def __init__(self):
        docs = []
        for tool in ["find", "tar", "grep", "sed", "du", "sort", "xargs", "rsync", "git", "git-log", "git-status",
                     "git-diff", "git-branch", "git-show", "git-checkout", "git-blame", "git-tag", "git-commit",
                     "journalctl", "systemctl", "pacman", "awk", "cut", "wc", "head", "tail", "uniq", "gzip", "zgrep",
                     "cp", "rm", "chmod", "ls"]:
            inv = F.inventory(tool)
            if not inv:
                continue
            if inv.summary:
                docs.append(f"[{tool}] {inv.summary}")
            seen = set()
            for name, o in inv.opts.items():
                if o.desc and o.desc not in seen and len(o.desc) > 30:
                    seen.add(o.desc)
                    docs.append(f"[{tool}] " + re.sub(r"\s+", " ", o.desc)[:300])
        self.docs = docs
        self.toks = [self._tok(d) for d in docs]
        self.df = Counter(t for ts in self.toks for t in set(ts))
        self.avg = sum(map(len, self.toks)) / len(self.toks)

    @staticmethod
    def _tok(s):
        return re.findall(r"[a-z0-9]+", s.lower())

    def tool_options(self, tool, q, k=5):
        """Option heads (first line) of `tool`'s documented options that best match q."""
        idx = [i for i, d in enumerate(self.docs) if d.startswith(f"[{tool}] -")]
        if not idx:
            return ""
        qt = set(self._tok(q))
        sc = sorted(idx, key=lambda i: -sum(self.toks[i].count(t) for t in qt))[:k]
        return "; ".join(re.split(r"\s{2,}|\n", self.docs[i][len(tool) + 3:])[0][:80] for i in sc)

    def top(self, q, k=6, budget=1200):
        qt = set(self._tok(q))
        N = len(self.docs)
        scores = []
        for i, ts in enumerate(self.toks):
            tf = Counter(ts)
            s = 0.0
            for t in qt:
                if t in tf:
                    idf = math.log(1 + (N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                    s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (0.25 + 0.75 * len(ts) / self.avg))
            scores.append(s)
        idx = sorted(range(N), key=lambda i: -scores[i])[:k]
        out, n = [], 0
        for i in idx:
            if n + len(self.docs[i]) > budget:
                break
            out.append(self.docs[i])
            n += len(self.docs[i])
        return "\n".join(out)


# ------------------------------------------------------------------ arms
def bm25_tools(bm25):
    return {d[1:].split("]")[0] for d in bm25.docs}


def run_arm(arm, task, ol: Ollama, S: Scorer | None, bm25: BM25 | None):
    req = task["request"]
    t0 = time.perf_counter()
    trace, calls = [], 0
    final, warn = "", False
    if arm in ("A0", "A"):
        out, _ = ol.gen(MODELS["base" if arm == "A0" else "planner"], planner_prompt(req))
        calls += 1
        final = clean_command(out)
    elif arm == "R":
        notes = bm25.top(req)
        user = f"{req}\n\nPossibly relevant man page notes:\n{notes}"
        out, _ = ol.gen(MODELS["ref"], chatml(PLANNER_SYS, user))
        calls += 1
        final = clean_command(out)
    else:  # B, C, Bq4, B2, Av2, Bv2
        planner = MODELS["planner_q4" if arm == "Bq4" else "planner2" if arm.endswith("v2") else "planner"]
        if arm.endswith("v2"):  # prompt v2: the fixture's own listing, cwd = home
            from .ctx import fixture_entries
            entries = fixture_entries(VARIANT)
            def pp(r, prev=None, reason=None):
                return planner_prompt_v2(r, "~", entries, prev, reason)
        else:
            pp = planner_prompt
        prev = reason = None
        drafts = []
        for attempt in range(1 if arm == "Av2" else MAX_ATTEMPTS):
            temp = 0.7 if (arm == "B2" and attempt > 0) else None
            out, _ = ol.gen(planner, pp(req, prev, reason), temperature=temp)
            calls += 1
            d = clean_command(out)
            rep = F.check(d) if d else None
            step = dict(attempt=attempt, draft=d, flag_ok=bool(rep and rep.ok),
                        flag_issues=[i.msg for i in rep.issues] if rep else ["empty"])
            trace.append(step)
            drafts.append((len(step["flag_issues"]) if not step["flag_ok"] else 0, attempt, d))
            if not step["flag_ok"]:
                prev, reason = d, (step["flag_issues"][0] if step["flag_issues"] else "empty command")
                if arm == "B2" and rep and rep.issues:
                    tool = rep.issues[0].tool
                    opts = bm25.tool_options(tool.replace("git-", "git-") if tool in bm25_tools(bm25) else tool.split("-")[0], req)
                    if opts:
                        reason += f". Documented {tool} options that may fit: {opts}"
                continue
            if arm in ("B", "Bq4", "B2", "Bv2") or (arm == "Av2"):
                final = d
                break
            # arm C: semantic review by the checker model with man excerpts for the used options
            t_ex = time.perf_counter()
            docs = F.excerpts(d)
            out, _ = ol.gen(MODELS["checker"], checker_prompt(req, d, docs))
            calls += 1
            verdict, fix = parse_checker(out)
            step.update(verdict=verdict, fix=fix, excerpt_chars=len(docs), excerpt_sec=time.perf_counter() - t_ex)
            if verdict in ("ok", "unparsed"):
                final = d
                break
            frep = F.check(fix) if fix else None
            step["fix_flag_ok"] = bool(frep and frep.ok)
            if frep and frep.ok:
                final = fix
                break
            prev, reason = d, f"a reviewer flagged it and suggested: {fix or '(nothing usable)'}"
        if not final:  # every attempt failed the flag checker: show the best draft with a warning
            warn = True
            final = sorted(drafts)[0][2] if drafts else ""
    latency = time.perf_counter() - t0
    row = dict(id=task["id"], tool=task["tool"], arm=arm, quant=QUANT[arm], request=req, final=final, warn=warn,
               latency=latency, calls=calls, trace=trace)
    if S is not None:
        sc = S.score(task, final)
        row.update(ok=sc["ok"], reason=sc["reason"], stdout=sc.get("stdout", ""), stderr=sc.get("stderr", ""), rc=sc.get("rc"))
        # ground truth for every draft the checker model judged (false-approve / false-reject)
        for st in trace:
            if "verdict" in st:
                st["draft_ok"] = S.score(task, st["draft"])["ok"]
                if st.get("fix"):
                    st["fix_ok"] = S.score(task, st["fix"])["ok"]
        named = [w for w in TOOL_WORDS if re.search(rf"\b{w}\b", req)]
        try:
            used = set(F.check(final).tools)
        except Exception:
            used = set()
        row["named_tools"] = named
        row["named_tool_used"] = all(w in used for w in named) if named else None
        row["flag_ok_final"] = bool(final) and F.check(final).ok
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks")
    ap.add_argument("out")
    ap.add_argument("--arms", default="A0,A,B,C,R")
    ap.add_argument("--variant", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--ids", default="")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks)]
    tasks = [t for t in tasks if t["split"] == a.split]
    if a.ids:
        keep = set(a.ids.split(","))
        tasks = [t for t in tasks if t["id"] in keep]
    global VARIANT
    VARIANT = a.variant
    S = None if a.no_score else Scorer(variant=a.variant)
    ol = Ollama(cpu=a.cpu)
    bm25 = BM25()
    done = set()
    if os.path.exists(a.out):
        done = {(r["id"], r["arm"]) for r in map(json.loads, open(a.out))}
    with open(a.out, "a") as f:
        for arm in a.arms.split(","):
            # warm-up: load the arm's models so load time is not counted as latency
            for m in {"A0": ["base"], "A": ["planner"], "B": ["planner"], "C": ["planner", "checker"], "R": ["ref"], "Bq4": ["planner_q4"], "B2": ["planner"], "Av2": ["planner2"], "Bv2": ["planner2"]}[arm]:
                ol.gen(MODELS[m], chatml(PLANNER_SYS, "hi"))
            n_ok = 0
            for i, t in enumerate(tasks):
                if (t["id"], arm) in done:
                    continue
                if S is not None and i and i % 40 == 0:
                    S.fx.rebuild()
                    S._ref.clear()
                    S._base_state = None
                row = run_arm(arm, t, ol, S, bm25)
                row["cpu"] = a.cpu
                row["variant"] = a.variant
                n_ok += bool(row.get("ok"))
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(arm, "done", n_ok, "/", len(tasks), flush=True)
    if S is not None:
        S.fx.cleanup()


if __name__ == "__main__":
    main()
