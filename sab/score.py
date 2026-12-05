"""Score a candidate command against a task's reference(s) by sandboxed execution."""
from __future__ import annotations

import re
import shlex
from collections import Counter

from . import sandbox

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def norm_line(l: str) -> str:
    l = re.sub(r"\s+", " ", l.strip())
    l = re.sub(r"(^|\s)\./", r"\1", l)          # ./src/x -> src/x
    l = re.sub(r"(\S)/(?=\s|$|:)", r"\1", l)     # data/ -> data
    return l


# rsync -v prints a timing-dependent summary ("sent 1,234 bytes  received 56 bytes  12,345.00 bytes/sec")
_VOLATILE = re.compile(r"bytes/sec|^total size is .* speedup is")


def norm_lines(s: str) -> list[str]:
    return [n for n in (norm_line(l) for l in s.splitlines()) if n and not _VOLATILE.search(n)]


def numbers(s: str) -> list[float]:
    # numbers only from tokens that are purely numeric, so file names like app.log.1 don't count
    out = []
    for tok in re.split(r"\s+", s.strip()):
        if _NUM.fullmatch(tok):
            out.append(float(tok))
    return out


def same_output(mode: str, a: str, b: str) -> bool:
    if mode == "ordered":
        return norm_lines(a) == norm_lines(b)
    if mode == "num":
        x, y = numbers(a), numbers(b)
        return len(x) == len(y) and all(abs(p - q) <= 1e-6 * max(1, abs(q)) for p, q in zip(x, y)) and len(x) > 0
    return Counter(norm_lines(a)) == Counter(norm_lines(b))


# ------------------------------------------------ systemctl-style equivalence (no execution)
_DROP = {"sudo", "--no-pager", "-l", "--full", "--no-legend"}


def norm_cmd(cmd: str) -> tuple | None:
    try:
        toks = shlex.split(cmd)
    except ValueError:
        return None
    toks = [t for t in toks if t not in _DROP]
    toks = [t[:-8] if t.endswith(".service") else t for t in toks]
    if not toks:
        return None
    # tool + verb stay in place, the rest is order-free
    head, rest = toks[:1], toks[1:]
    return tuple(head) + tuple(sorted(rest))


class Scorer:
    """Caches reference results for one fixture build."""

    def __init__(self, fx: sandbox.Fixture | None = None, timeout: float = 10.0, variant: int = 0):
        self.fx = fx or sandbox.Fixture(variant=variant)
        self.timeout = timeout
        self._ref: dict[str, list[sandbox.Result]] = {}
        self._base_state: str | None = None

    def base_state(self) -> str:
        if self._base_state is None:
            self._base_state = sandbox.run("true", self.fx).state
        return self._base_state

    def refs(self, task) -> list[sandbox.Result]:
        if task["id"] not in self._ref:
            self._ref[task["id"]] = [sandbox.run(r, self.fx, self.timeout, task.get("setup", ""), task.get("check", ""))
                                     for r in task["refs"]]
        return self._ref[task["id"]]

    def score(self, task, cand: str) -> dict:
        """-> {ok, reason, result}"""
        if not cand or not cand.strip():
            return {"ok": False, "reason": "empty"}
        if task["mode"] == "equiv":
            n = norm_cmd(cand)
            ok = n is not None and any(n == norm_cmd(r) for r in task["refs"])
            return {"ok": ok, "reason": "equiv" if ok else "not-equivalent"}
        res = sandbox.run(cand, self.fx, self.timeout, task.get("setup", ""), task.get("check", ""))
        if res.timed_out:
            return {"ok": False, "reason": "timeout", "stderr": res.stderr[:300]}
        for ref in self.refs(task):
            if task["mode"] == "state":
                if res.state == ref.state:
                    return {"ok": True, "reason": "state-match"}
            else:
                if same_output(task["mode"], res.stdout, ref.stdout) and (
                        not task.get("also_state") or res.state == ref.state):
                    return {"ok": True, "reason": "output-match"}
        return {"ok": False, "reason": "mismatch", "rc": res.rc, "stdout": res.stdout[:400], "stderr": res.stderr[:300]}
