"""Generate (request, command) training pairs keylessly with `claude -p`.

The generator sees: a description of the fixture, the tool's man-page options, and the
SEED tasks for that tool as style examples. It never sees the test split.
For every generated batch, a second independent call writes commands for the same
requests (without seeing the first answers); filter.py keeps a pair only when both
commands execute to the same result.

Every claude call is logged to gen/calls.jsonl (for the call count in the report).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import flagcheck as F
from . import sandbox

HEAVY = Path(os.environ.get("SAB_HEAVY", "/mnt/offload/shell-assist-bench"))
GEN = HEAVY / "data" / "gen"
SCRATCH = HEAVY / "tmp" / "claude-cwd"
MODEL = os.environ.get("SAB_GEN_MODEL", "sonnet")

TOOL_MAN = {
    "find": ["find"], "tar": ["tar"], "grep": ["grep"], "sed": ["sed"], "du": ["du", "sort"], "xargs": ["xargs", "find"],
    "rsync": ["rsync"], "git": ["git-log", "git-status", "git-diff", "git-branch", "git-show"],
    "journalctl": ["journalctl"], "systemctl": ["systemctl"], "pacman": ["pacman"],
    "text": ["awk", "cut", "wc", "head", "tail", "uniq"],
}
FOCUS = [
    "everyday, simple requests a typical user would ask; mostly single commands",
    "requests that need combining tools with pipes, xargs, or $(...), or careful quoting (spaces in names, globs, regex)",
    "less common but genuinely useful options of the tool; requests phrased casually, tersely, or indirectly",
    "requests that modify files (create, delete, edit, copy, archive, change permissions) where it makes sense for this tool, plus read-only ones with precise output requirements",
    "requests phrased as a goal or problem rather than a command (e.g. 'I'm running low on space, what's eating it in data?'), as a non-expert would write them",
]


def describe_fixture() -> str:
    fx = sandbox.Fixture()
    r = sandbox.run(
        "find . -path ./repo/.git -prune -o -printf '%y %6s %p\\n' | sort -k3; echo; "
        "echo '--- head -3 logs/app.log'; head -3 logs/app.log; echo '--- head -2 logs/access.log'; head -2 logs/access.log; "
        "echo '--- data/users.csv'; cat data/users.csv; echo '--- config/app.conf'; cat config/app.conf; "
        "echo '--- git -C repo log --oneline --all --decorate'; git -C repo log --oneline --decorate --all; git -C repo branch; "
        "echo '--- git status'; git -C repo status --short; "
        "echo '--- journal units'; journalctl -o cat -F _SYSTEMD_UNIT | sort; echo '--- journalctl --list-boots'; journalctl --list-boots; "
        "echo '--- some installed packages'; pacman -Qq | awk 'NR%25==1' | tr '\\n' ' '", fx, timeout=30)
    fx.cleanup()
    return r.stdout


def man_excerpt(tool_group: str, limit: int = 9000) -> str:
    out = []
    per = limit // len(TOOL_MAN[tool_group])
    for key in TOOL_MAN[tool_group]:
        raw = F.harvester().raw(key)
        txt = raw["help"] if 1500 < len(raw["help"]) < per * 2 else raw["man"]
        txt = re.sub(r"[ \t]+", " ", txt)
        out.append(f"===== {key} =====\n{txt[:per]}")
    return "\n".join(out)


def claude(prompt: str, tag: str) -> str:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = subprocess.run(["claude", "-p", "--model", MODEL, "--tools", "", "--no-session-persistence"],
                       input=prompt, capture_output=True, text=True, cwd=SCRATCH, timeout=900)
    with open(GEN / "calls.jsonl", "a") as f:
        f.write(json.dumps(dict(tag=tag, model=MODEL, rc=p.returncode, seconds=round(time.time() - t0, 1),
                                prompt_chars=len(prompt), out_chars=len(p.stdout))) + "\n")
    if p.returncode != 0:
        raise RuntimeError(f"claude failed ({tag}): {p.stderr[:300]}")
    return p.stdout


def parse_jsonl(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


GEN_PROMPT = """You are generating training data for a small model that turns English requests into ONE bash command line.

The commands will be executed (in a sandbox, as an ordinary user, current directory = home) on an Arch Linux machine whose home directory looks exactly like this:

<fixture>
{fixture}
</fixture>

Tool focus for this batch: **{tool}**. Most commands must use {tool} as the main tool (pipes with other standard tools are fine).
Style of this batch: {focus}.

Here are a few example requests in the expected style (do NOT repeat them or trivially rephrase them):
{examples}

Relevant documentation:
<docs>
{docs}
</docs>

Write {n} NEW, diverse pairs. Rules:
- The request is what a user would type: natural English, varied phrasing and length. It must name the concrete paths/units/packages it is about (from the fixture above), and say what output it wants when that matters (e.g. "just the names", "largest first", "count").
- The command is a single bash command line, correct for GNU/Linux tools as installed on Arch, that does exactly what the request says and runs successfully on the fixture above. No sudo, no network, no interactive programs, no pagers, nothing that waits for input, nothing that follows logs forever.
- journalctl/systemctl/pacman commands query the system (journal units and boots are listed above; pacman queries the local package database, -Q operations only).
- Vary the options used; prefer correct over clever.
Output ONLY JSON lines, one object per line, no prose, no code fences:
{{"request": "...", "command": "..."}}
"""

VERIFY_PROMPT = """Translate each English request into ONE bash command line for GNU/Linux on Arch, run as an ordinary user in the home directory described below. No sudo, no network, no pagers, nothing interactive.

<fixture>
{fixture}
</fixture>

Requests:
{requests}

Output ONLY JSON lines, one per request, in the same order, no prose, no code fences:
{{"i": <number>, "command": "..."}}
"""


def gen_batch(tool: str, b: int, fixture: str, seeds: list[dict], n: int = 45) -> dict:
    out = GEN / f"{tool}-{b}.json"
    if out.exists():
        return json.loads(out.read_text())
    ex = "\n".join(f"- {s['request']}  ->  {s['refs'][0]}" for s in seeds) or "(none)"
    prompt = GEN_PROMPT.format(fixture=fixture, tool=tool, focus=FOCUS[b % len(FOCUS)], examples=ex,
                               docs=man_excerpt(tool), n=n)
    pairs = parse_jsonl(claude(prompt, f"gen:{tool}:{b}"))
    pairs = [p for p in pairs if isinstance(p.get("request"), str) and isinstance(p.get("command"), str)]
    reqs = "\n".join(f"{i}. {p['request']}" for i, p in enumerate(pairs))
    ver = parse_jsonl(claude(VERIFY_PROMPT.format(fixture=fixture, requests=reqs), f"verify:{tool}:{b}"))
    vmap = {v.get("i"): v.get("command") for v in ver}
    for i, p in enumerate(pairs):
        p["command2"] = vmap.get(i)
        p["tool"] = tool
        p["batch"] = b
    d = {"tool": tool, "batch": b, "pairs": pairs}
    out.write_text(json.dumps(d, indent=1))
    return d


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(l) for l in open(sys.argv[1])]
    seeds = [t for t in tasks if t["split"] == "seed"]  # the test split is never read here
    batches = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    fpath = GEN / "fixture_description.txt"
    if not fpath.exists():
        fpath.write_text(describe_fixture())
    fixture = fpath.read_text()
    for tool in TOOL_MAN:  # warm the man cache single-threaded
        man_excerpt(tool)
    F.harvester().save()
    jobs = [(tool, b) for b in range(batches) for tool in TOOL_MAN]
    with cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(gen_batch, tool, b, fixture, [s for s in seeds if s["tool"] == tool]): (tool, b) for tool, b in jobs}
        for f in cf.as_completed(futs):
            tool, b = futs[f]
            try:
                d = f.result()
                print(f"{tool}-{b}: {len(d['pairs'])} pairs", flush=True)
            except Exception as e:
                print(f"{tool}-{b}: FAILED {e}", flush=True)


if __name__ == "__main__":
    main()
